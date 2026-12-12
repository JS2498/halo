"""Scores ft-inkling general-ability replies; a truncated reply counts as a failure. GSM8K: right when the final
answer's number equals the reference, read as the last boxed or bold number, else the last number ("right"), and as
the plain last number ("right_last_number", which misses a right bold answer followed by a check line). IFEval:
lm-eval's instruction checkers, prompt-level and instruction-level, strict and loose (needs lm_eval[ifeval]).
    python score_general.py <replies-gsm8k150.jsonl | replies-ifeval150.jsonl> [more files...]"""
import json
import random
import re
import sys

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
MARKED = re.compile(r"\\boxed\{([^}]*)\}|\*\*([^*]+)\*\*")


def _matches(numbers: list[str], reference: str) -> bool:
    return bool(numbers) and abs(float(numbers[-1].replace(",", "")) - float(reference)) < 1e-6


def gsm8k(rows: list[dict]) -> dict:
    right = right_last_number = 0
    for row in rows:
        if row["truncated"]:
            continue
        answer = row["answer"].replace("$", "")
        marked = [b or s for b, s in MARKED.findall(answer) if NUMBER.search(b or s)]
        right += _matches(NUMBER.findall(marked[-1] if marked else answer), row["reference"])
        right_last_number += _matches(NUMBER.findall(answer), row["reference"])
    return {"n": len(rows), "accuracy": round(right / len(rows), 4), "right": right,
            "right_last_number": right_last_number, "truncated": sum(bool(r["truncated"]) for r in rows)}


def ifeval(rows: list[dict]) -> dict:
    from lm_eval.tasks.ifeval.utils import (  # noqa: PLC0415  (optional: only this scorer needs lm_eval)
        InputExample, test_instruction_following_loose, test_instruction_following_strict)
    from langdetect import DetectorFactory  # noqa: PLC0415  (lm_eval's language check samples; seed it to repeat)
    DetectorFactory.seed = 0
    random.seed(0)  # a letter-frequency check given a non-letter (IFEval key 1122 asks for "#") draws a random letter
    totals = {"prompt_strict": 0, "prompt_loose": 0, "inst_strict": 0, "inst_loose": 0, "inst_n": 0}
    for row in rows:
        example = InputExample(key=row["id"], instruction_id_list=row["instruction_id_list"], prompt=row["prompt"],
                               kwargs=[{k: v for k, v in kw.items() if v is not None} for kw in row["kwargs"]])
        reply = "" if row["truncated"] else row["answer"]
        strict = test_instruction_following_strict(example, reply)
        loose = test_instruction_following_loose(example, reply)
        totals["prompt_strict"] += strict.follow_all_instructions
        totals["prompt_loose"] += loose.follow_all_instructions
        totals["inst_strict"] += sum(strict.follow_instruction_list)
        totals["inst_loose"] += sum(loose.follow_instruction_list)
        totals["inst_n"] += len(strict.follow_instruction_list)
    n = len(rows)
    return {"n": n, "prompt_strict": round(totals["prompt_strict"] / n, 4),
            "prompt_loose": round(totals["prompt_loose"] / n, 4),
            "inst_strict": round(totals["inst_strict"] / totals["inst_n"], 4),
            "inst_loose": round(totals["inst_loose"] / totals["inst_n"], 4),
            "truncated": sum(bool(r["truncated"]) for r in rows)}


def main() -> None:
    for path in sys.argv[1:]:
        rows = [json.loads(line) for line in open(path)]
        scorer = gsm8k if rows[0]["source"] == "gsm8k" else ifeval
        print(path, json.dumps(scorer(rows)))


if __name__ == "__main__":
    main()
