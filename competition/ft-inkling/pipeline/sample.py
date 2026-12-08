"""ft-inkling A data: k sampled replies of base Inkling-2-Mini per question at one effort; rows append per batch and a
rerun skips questions already sampled."""

import argparse
import json
import time
from pathlib import Path

import torch

from scripts.inference.eval_ot_lite import MODEL, MODEL_REVISION, load_model, load_tokenizer
from scripts.inference.ot_lite_scoring import final_text


@torch.inference_mode()
def run_batch(model, tokenizer, batch, args, sink, eos) -> None:
    texts = [tokenizer.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                           reasoning_effort=args.reasoning_effort) for r in batch]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    out = model.generate(**inputs, do_sample=True, num_return_sequences=args.samples, max_new_tokens=args.max_new_tokens,
                         pad_token_id=tokenizer.pad_token_id)
    prompt_len = inputs["input_ids"].shape[1]
    for i, tokens in enumerate(out[:, prompt_len:]):
        row = batch[i // args.samples]
        kept = tokens[tokens != tokenizer.pad_token_id]
        generated = tokenizer.decode(kept, skip_special_tokens=False)
        sink.write(json.dumps({**row, "sample": i % args.samples, "generated": generated, "answer": final_text(generated),
                               "tokens": len(kept), "truncated": not bool((tokens == eos).any())}) + "\n")
    sink.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--reasoning_effort", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rows = [json.loads(line) for line in open(args.prompts)]
    done = {json.loads(line)["id"] for line in open(args.out)} if Path(args.out).exists() else set()
    rows = [r for r in rows if r["id"] not in done]
    rows.sort(key=lambda r: len(r["prompt"]))
    tokenizer = load_tokenizer(MODEL, MODEL_REVISION)
    model = load_model(None, None, tokenizer)
    eos = model.generation_config.eos_token_id
    with open(args.out, "a") as sink:
        for start in range(0, len(rows), args.batch_size):
            began = time.perf_counter()
            run_batch(model, tokenizer, rows[start : start + args.batch_size], args, sink, eos)
            print(f"rows {start}+: {time.perf_counter() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
