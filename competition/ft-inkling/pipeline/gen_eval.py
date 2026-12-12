"""ft-inkling A eval: Inkling-2-Mini (optionally with a LoRA adapter) replies to one prompt file, greedy, through transformers on one GPU. Appends one
JSON row per prompt to --out after every batch; a row's optional "system" field becomes a system message before the user
turn. A batch that runs out of memory is split in half and retried."""

import argparse
import json
import time

import torch

from scripts.inference.eval_ot_lite import MODEL, MODEL_REVISION, load_model, load_tokenizer
from scripts.inference.ot_lite_scoring import final_text


@torch.inference_mode()
def generate(model, tokenizer, batch, args, sink, eos) -> None:
    texts = [
        tokenizer.apply_chat_template(
            ([{"role": "system", "content": r["system"]}] if r.get("system") else [])
            + [{"role": "user", "content": r["prompt"]}],
            tokenize=False,
            reasoning_effort=args.reasoning_effort,
        )
        for r in batch
    ]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    try:
        out = model.generate(
            **inputs, do_sample=False, max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id
        )
    except torch.OutOfMemoryError:
        if len(batch) == 1:
            raise
        out = None
    # Split outside the handler: the live exception's traceback would keep the failed batch's activations allocated.
    if out is None:
        del inputs
        torch.cuda.empty_cache()
        print(f"OOM at {len(batch)}; splitting", flush=True)
        half = len(batch) // 2
        generate(model, tokenizer, batch[:half], args, sink, eos)
        generate(model, tokenizer, batch[half:], args, sink, eos)
        return
    for row, tokens in zip(batch, out[:, inputs["input_ids"].shape[1] :], strict=True):
        kept = tokens[tokens != tokenizer.pad_token_id]
        generated = tokenizer.decode(kept, skip_special_tokens=False)
        sink.write(json.dumps({**row, "generated": generated, "answer": final_text(generated), "tokens": len(kept),
                               "truncated": not bool((tokens == eos).any())}) + "\n")
    sink.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--max_new_tokens", type=int, required=True)
    parser.add_argument("--reasoning_effort", type=float, default=0.9)
    parser.add_argument("--adapter_dir", default=None)
    args = parser.parse_args()
    rows = [json.loads(line) for line in open(args.prompts)]
    rows.sort(key=lambda r: len(r["prompt"]))  # like lengths share a batch, so padding stays small
    tokenizer = load_tokenizer(MODEL, MODEL_REVISION)
    model = load_model(None, args.adapter_dir, tokenizer)
    eos = model.generation_config.eos_token_id
    with open(args.out, "a") as sink:
        for start in range(0, len(rows), args.batch_size):
            began = time.perf_counter()
            generate(model, tokenizer, rows[start : start + args.batch_size], args, sink, eos)
            print(f"rows {start}+: {time.perf_counter() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
