"""T1 + T3: for each question, base Inkling-2-Mini's hidden states at the last prompt token (every layer output the
model returns), then k sampled replies at one effort. Rows append per batch; features save per batch to one .pt."""

import argparse
import json
import time
from pathlib import Path

import torch

from scripts.inference.eval_ot_lite import MODEL, MODEL_REVISION, load_model, load_tokenizer
from scripts.inference.ot_lite_scoring import final_text


@torch.inference_mode()
def run_batch(model, tokenizer, batch, args, sink, eos, features) -> None:
    texts = [tokenizer.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                           reasoning_effort=args.reasoning_effort) for r in batch]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    states = model(**inputs, output_hidden_states=True).hidden_states  # left padding: the last position is the prompt's end
    stacked = torch.stack([h[:, -1, :].float() for h in states], dim=1).cpu()  # [batch, layers, dim]
    for row, vector in zip(batch, stacked, strict=True):
        features[row["id"]] = vector.half()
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
    parser.add_argument("--features", required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--reasoning_effort", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rows = [json.loads(line) for line in open(args.prompts)]
    rows.sort(key=lambda r: len(r["prompt"]))
    tokenizer = load_tokenizer(MODEL, MODEL_REVISION)
    model = load_model(None, None, tokenizer)
    eos = model.generation_config.eos_token_id
    features = {}
    with open(args.out, "a") as sink:
        for start in range(0, len(rows), args.batch_size):
            began = time.perf_counter()
            run_batch(model, tokenizer, rows[start : start + args.batch_size], args, sink, eos, features)
            torch.save(features, args.features)
            print(f"rows {start}+: {time.perf_counter() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
