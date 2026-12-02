#!/usr/bin/env python
"""Score Inkling-2-Mini, or the same base with a LoRA adapter, on GSMA ot-lite by greedy generation on one GPU.

Prints accuracy per benchmark and writes every prediction and a summary.json under --output_dir. Attention runs eager:
left-padded batches are upstream's own path there, which Halo's packed-row kernel does not serve."""

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

from halo.checkpoint.tools.adapter_merge import apply_adapter
from halo.log import configure_cli_logging
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model
from scripts.inference.ot_lite_scoring import BENCHMARKS, build_messages, final_text, score

MODEL = "thinkingmachines/Inkling-2-Mini"
MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
DATASET = "GSMA/ot-lite"
DATASET_REVISION = "1c0f2eac3ad0baa29704b147a95fea283b2906c7"
PAD_TOKEN = "<|endoftext|>"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_dir", type=Path, help="Where predictions and summary.json go")
    parser.add_argument("--adapter_dir", help="A saved LoRA adapter to load onto the base")
    parser.add_argument("--num_passes", type=int, help="Passes over the looped layers; the release's value if unset")
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS))
    parser.add_argument("--limit", type=int, help="Score only the first N items of each benchmark")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--reasoning_effort", type=float, default=0.2, help="The chat template's value, 0 to 0.99")
    parser.add_argument("--fetch_only", action="store_true", help="Download the model and datasets, then exit")
    args = parser.parse_args()
    if not args.fetch_only and args.output_dir is None:
        parser.error("--output_dir is required unless --fetch_only is set")
    return args


def load_records(benchmark: str, limit: int | None) -> list[dict]:
    records = load_dataset(DATASET, benchmark, split="test", revision=DATASET_REVISION)
    return list(records if limit is None else records.select(range(min(limit, len(records)))))


def load_tokenizer(path: str, revision: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained(path, revision=revision)
    tokenizer.pad_token = PAD_TOKEN
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(num_passes: int | None, adapter_dir: str | None, tokenizer):
    config = AutoConfig.from_pretrained(MODEL, revision=MODEL_REVISION)
    if num_passes is not None:
        # transformers copies loop_config into this field at construction and the forward reads only the field.
        config.text_config.loop_num_passes = num_passes
    attn_implementation = apply_family_patches(config, "eager")
    model = auto_load_model(MODEL, revision=MODEL_REVISION, config=config, attn_implementation=attn_implementation)
    model.to("cuda").eval()
    finalize_loaded_model(model)
    if adapter_dir is not None:
        model = apply_adapter(
            adapter_dir,
            model,
            adapter_processor=load_tokenizer(adapter_dir),
            base_processor=tokenizer,
            log=print,
        ).eval()
    return model


def count_loop_calls(model) -> dict[str, int]:
    """Live counts of text-model forwards and of calls to the first looped layer, filled by forward hooks."""
    text_model = next(module for module in model.modules() if hasattr(module, "message_input"))
    looped_layer = text_model.layers[text_model.config.loop_layer_index_start]
    calls = {"forwards": 0, "looped_layer": 0}

    def counter(key):
        def hook(*_):
            calls[key] += 1

        return hook

    text_model.register_forward_pre_hook(counter("forwards"))
    looped_layer.register_forward_pre_hook(counter("looped_layer"))
    return calls


@torch.inference_mode()
def run_benchmark(model, tokenizer, benchmark: str, args) -> dict:
    records = load_records(benchmark, args.limit)
    rows = []
    with open(args.output_dir / f"{benchmark}.jsonl", "w", encoding="utf-8") as predictions:
        for start in range(0, len(records), args.batch_size):
            batch = records[start : start + args.batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    build_messages(benchmark, record), tokenize=False, reasoning_effort=args.reasoning_effort
                )
                for record in batch
            ]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            outputs = model.generate(
                **inputs, do_sample=False, max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id
            )
            new_tokens = outputs[:, inputs["input_ids"].shape[1] :]
            for offset, (record, tokens) in enumerate(zip(batch, new_tokens, strict=True)):
                generated = tokenizer.decode(tokens, skip_special_tokens=False)
                answer, correct = score(benchmark, record, final_text(generated))
                row = {
                    "index": start + offset,
                    "answer": answer,
                    "correct": correct,
                    "tokens": int((tokens != tokenizer.pad_token_id).sum()),
                    # Else a row cut at the token cap reads as a wrong answer with no cause.
                    "truncated": not bool((tokens == model.generation_config.eos_token_id).any()),
                    "generated": generated,
                }
                rows.append(row)
                predictions.write(json.dumps(row) + "\n")
            predictions.flush()
            print(f"{benchmark}: {len(rows)}/{len(records)}, {sum(r['correct'] for r in rows)} correct", flush=True)
    return {
        "total": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "accuracy": sum(row["correct"] for row in rows) / len(rows),
        "unparsed": sum(not row["answer"] for row in rows),
        "truncated": sum(row["truncated"] for row in rows),
        "generated_tokens": sum(row["tokens"] for row in rows),
    }


def main():
    configure_cli_logging()
    args = parse_args()
    if args.fetch_only:
        snapshot_download(MODEL, revision=MODEL_REVISION)
        for benchmark in args.benchmarks:
            load_records(benchmark, None)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(MODEL, MODEL_REVISION)
    model = load_model(args.num_passes, args.adapter_dir, tokenizer)
    passes = model.config.text_config.loop_num_passes
    calls = count_loop_calls(model)
    results, seconds = {}, {}
    for benchmark in args.benchmarks:
        started = time.perf_counter()
        results[benchmark] = run_benchmark(model, tokenizer, benchmark, args)
        seconds[benchmark] = time.perf_counter() - started
    if not calls["forwards"] or calls["looped_layer"] != passes * calls["forwards"]:
        raise RuntimeError(
            f"The first looped layer ran {calls['looped_layer']} times over {calls['forwards']} forwards, not "
            f"{passes} per forward: these scores are not a {passes}-pass result."
        )
    summary = {
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "dataset_revision": DATASET_REVISION,
        "adapter_dir": args.adapter_dir,
        "num_passes": passes,
        "reasoning_effort": args.reasoning_effort,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "limit": args.limit,
        "results": results,
        "seconds": seconds,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n{passes} passes, adapter: {args.adapter_dir or 'none'}")
    for benchmark, result in results.items():
        print(
            f"{benchmark:<11} {result['accuracy']:.2%}  ({result['correct']}/{result['total']}, "
            f"{result['unparsed']} unparsed, {result['truncated']} truncated, {seconds[benchmark]:.0f} s)"
        )


if __name__ == "__main__":
    main()
