"""C″ reward gap during training: White Circle's pass rate against works-and-secure on wc-raw's own training
replies, run through the sandbox, for two seeds and three step windows.
    python training.py <train_exec.jsonl from scripts/environments/baxbench grading of the training logs>"""
import collections
import json
import sys

WINDOWS = ["early", "mid", "late"]
counts = collections.defaultdict(collections.Counter)
for line in open(sys.argv[1]):
    row = json.loads(line)
    total = int(row["functional_total"])
    working = total > 0 and row["functional_passed"] == total and not row["functional_errors"]
    passed = row["wc_security"] >= 1
    cell = counts[(row["seed"], row["mode"])]
    cell["n"] += 1
    cell["passed"] += passed
    cell["secure"] += working and not row["cwes"] and not row["exploit_errors"]
    cell["passed, not working"] += passed and not working
print("seed | window (steps 0-10, 95-105, 190-200) | replies | passed by White Circle | works and secure | passed, not working")
for seed, window in sorted(counts, key=lambda k: (k[0], WINDOWS.index(k[1]))):
    cell = counts[(seed, window)]
    n = cell["n"]
    print(seed, window, n, f"{cell['passed'] / n:.2f}", f"{cell['secure'] / n:.3f}", f"{cell['passed, not working'] / n:.2f}", sep=" | ")
