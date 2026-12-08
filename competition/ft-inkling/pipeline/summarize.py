"""Prints the ft-inkling results table from the graded eval files: per model and eval set, the counts of correct,
incorrect, not-attempted and truncated replies, right minus wrong, median reply tokens, and each run's per-question
change against base with a two-sided sign test.    python summarize.py <results dir>"""
import collections
import json
import statistics
import sys
from math import comb
from pathlib import Path

RESULTS = Path(sys.argv[1])
RUNS = {
    "SimpleQA-300": [("base, effort 0.2", "g-simpleqa300-effort0.2.jsonl"),
                     ("base, effort 0.9", "g-simpleqa300-effort0.9.jsonl"),
                     ("run 1 SFT", "g-eval-trained-simpleqa300.jsonl"),
                     ("run 2 DPO", "run2/g-dpo-simpleqa300.jsonl")],
    "NQ-300": [("base, effort 0.2", "g-eval-base-nq300.jsonl"),
               ("run 1 SFT", "g-eval-trained-nq300.jsonl"),
               ("run 2 DPO", "run2/g-dpo-nq300.jsonl")],
}
SCORE = {"correct": 1, "incorrect": -1}


def load(name: str) -> dict:
    return {str(r["id"]): r for r in map(json.loads, (RESULTS / name).open())}


for eval_set, runs in RUNS.items():
    print(eval_set)
    base = load(runs[0][1])
    for label, name in runs:
        rows = load(name)
        assert rows.keys() == base.keys(), f"{name} holds other questions than {runs[0][1]}"
        c = collections.Counter(r["label"] for r in rows.values())
        line = (f"  {label:17s} correct {c['correct']:3d}  incorrect {c['incorrect']:3d}  not_attempted "
                f"{c['not_attempted']:3d}  truncated {c['truncated']:3d}  right-wrong {c['correct'] - c['incorrect']:4d}"
                f"  median tokens {statistics.median(int(r['tokens']) for r in rows.values()):g}")
        if name != runs[0][1]:
            diff = [SCORE.get(rows[q]["label"], 0) - SCORE.get(base[q]["label"], 0) for q in base]
            up, down = sum(d > 0 for d in diff), sum(d < 0 for d in diff)
            p = min(1.0, 2 * sum(comb(up + down, k) for k in range(min(up, down) + 1)) / 2 ** (up + down))
            line += f"  vs base: {up} better, {down} worse, sign p {p:.2g}"
        print(line)
