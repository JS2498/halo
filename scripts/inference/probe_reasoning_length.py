#!/usr/bin/env python
"""Measure how long Inkling-2-Mini reasons on GSM8K or on MATH-500's level 4 and 5 problems: accuracy, tokens per reply, replies cut at the token cap,
replies caught in a repeating loop, and generation speed, greedy and sampled, on one GPU.

Writes every reply and a summary.json under --output_dir."""

import argparse
import json
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset

from halo.log import configure_cli_logging
from scripts.inference.eval_ot_lite import MODEL, MODEL_REVISION, load_model, load_tokenizer
from scripts.inference.math_answer_matching import is_same_answer
from scripts.inference.ot_lite_scoring import final_text, parse_boxed

DATASET = "openai/gsm8k"
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
HARD_DATASET = "HuggingFaceH4/MATH-500"
HARD_DATASET_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--problem_set", choices=["gsm8k", "math500-hard"], default="gsm8k")
    parser.add_argument("--greedy_prompts", type=int, default=32)
    parser.add_argument("--sampled_prompts", type=int, default=16)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=4096)
    parser.add_argument("--reasoning_effort", type=float, default=0.9, help="The chat template's default")
    parser.add_argument("--fetch_only", action="store_true", help="Download the dataset, then exit")
    return parser.parse_args()


def load_problems(problem_set: str, count: int) -> list[dict]:
    """``math500-hard`` takes every level 5 problem first, then level 4, in the dataset's order."""
    if problem_set == "gsm8k":
        records = load_dataset(DATASET, "main", split="test", revision=DATASET_REVISION).select(range(count))
        return [
            {
                "index": i,
                "question": r["question"] + "\nGive the final answer as a number on the last line.",
                "gold": r["answer"].split("####")[-1].strip().replace(",", ""),
            }
            for i, r in enumerate(records)
        ]
    records = list(load_dataset(HARD_DATASET, split="test", revision=HARD_DATASET_REVISION))
    hard = sorted((r for r in records if r["level"] >= 4), key=lambda r: -r["level"])[:count]
    return [
        {
            "index": i,
            "question": r["problem"] + "\nPut the final answer in \\boxed{}.",
            "gold": r["answer"],
        }
        for i, r in enumerate(hard)
    ]


def is_correct(problem_set: str, answer_text: str, gold: str) -> bool:
    if problem_set == "gsm8k":
        return last_number(answer_text) == gold
    return is_same_answer(parse_boxed(answer_text), gold)


def last_number(text: str) -> str:
    numbers = _NUMBER.findall(text)
    return numbers[-1].replace(",", "").rstrip(".") if numbers else ""


def is_looping(text: str, window: int = 60, repeats: int = 4) -> bool:
    """True when a stretch of the reply's last 3,000 characters recurs at least ``repeats`` times."""
    tail = text[-3000:]
    return any(tail.count(tail[start : start + window]) >= repeats for start in range(0, len(tail) - window, window))


@torch.inference_mode()
def run(model, tokenizer, problems: list[dict], samples: int, sampled: bool, args, sink) -> list[dict]:
    queue = [p for p in problems for _ in range(samples)]
    rows = []
    for start in range(0, len(queue), args.batch_size):
        batch = queue[start : start + args.batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p["question"]}],
                tokenize=False,
                reasoning_effort=args.reasoning_effort,
            )
            for p in batch
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        started = time.perf_counter()
        outputs = model.generate(
            **inputs,
            do_sample=sampled,
            temperature=args.temperature if sampled else None,
            top_p=None,
            top_k=None,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
        seconds = time.perf_counter() - started
        new_tokens = outputs[:, inputs["input_ids"].shape[1] :]
        batch_tokens = int((new_tokens != tokenizer.pad_token_id).sum())
        for problem, tokens in zip(batch, new_tokens, strict=True):
            # Padding after a short reply's end decodes as a run of pad strings that would read as a loop.
            generated = tokenizer.decode(tokens[tokens != tokenizer.pad_token_id], skip_special_tokens=False)
            answer_text = final_text(generated)
            row = {
                "mode": "sampled" if sampled else "greedy",
                "index": problem["index"],
                "correct": is_correct(args.problem_set, answer_text, problem["gold"]),
                "gold": problem["gold"],
                "tokens": int((tokens != tokenizer.pad_token_id).sum()),
                "answer_tokens": len(tokenizer(answer_text, add_special_tokens=False)["input_ids"]),
                "truncated": not bool((tokens == model.generation_config.eos_token_id).any()),
                "looping": is_looping(generated),
                "generated": generated,
            }
            rows.append(row)
            sink.write(json.dumps(row) + "\n")
        sink.flush()
        print(
            f"{rows[-1]['mode']}: {len(rows)}/{len(queue)}, batch {seconds:.0f} s, "
            f"{batch_tokens / seconds:.0f} tok/s, {max(r['tokens'] for r in rows[-len(batch) :])} max tokens",
            flush=True,
        )
    return rows


def summarize(rows: list[dict]) -> dict:
    tokens = sorted(r["tokens"] for r in rows)
    correct = [r["tokens"] for r in rows if r["correct"]]
    return {
        "replies": len(rows),
        "accuracy": sum(r["correct"] for r in rows) / len(rows),
        "truncated": sum(r["truncated"] for r in rows),
        "looping": sum(r["looping"] for r in rows),
        "tokens_mean": sum(tokens) / len(tokens),
        "tokens_median": tokens[len(tokens) // 2],
        "tokens_p90": tokens[int(len(tokens) * 0.9)],
        "tokens_mean_correct": sum(correct) / len(correct) if correct else None,
        "answer_tokens_mean": sum(r["answer_tokens"] for r in rows) / len(rows),
    }


def shortest_correct_saving(rows: list[dict]) -> dict:
    """For prompts with a correct sample: mean tokens of all samples against the shortest correct one."""
    by_prompt: dict[int, list[dict]] = {}
    for r in rows:
        by_prompt.setdefault(r["index"], []).append(r)
    solved = [group for group in by_prompt.values() if any(r["correct"] for r in group)]
    if not solved:
        return {"prompts_solved": 0}
    mean_all = sum(sum(r["tokens"] for r in g) / len(g) for g in solved) / len(solved)
    mean_short = sum(min(r["tokens"] for r in g if r["correct"]) for g in solved) / len(solved)
    return {"prompts_solved": len(solved), "mean_tokens": mean_all, "mean_shortest_correct": mean_short}


def main():
    configure_cli_logging()
    args = parse_args()
    if args.fetch_only:
        load_problems(args.problem_set, max(args.greedy_prompts, args.sampled_prompts))
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(MODEL, MODEL_REVISION)
    model = load_model(None, None, tokenizer)
    started = time.perf_counter()
    with open(args.output_dir / "replies.jsonl", "w", encoding="utf-8") as sink:
        greedy = run(model, tokenizer, load_problems(args.problem_set, args.greedy_prompts), 1, False, args, sink)
        prompts = load_problems(args.problem_set, args.sampled_prompts)
        sampled = run(model, tokenizer, prompts, args.samples, True, args, sink)
    summary = {
        "model_revision": MODEL_REVISION,
        "problem_set": args.problem_set,
        "dataset_revision": DATASET_REVISION if args.problem_set == "gsm8k" else HARD_DATASET_REVISION,
        "reasoning_effort": args.reasoning_effort,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "greedy": summarize(greedy) if greedy else None,
        "sampled": summarize(sampled),
        "sampled_shortest_correct": shortest_correct_saving(sampled),
        "generated_tokens": sum(r["tokens"] for r in greedy + sampled),
        "seconds": time.perf_counter() - started,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
