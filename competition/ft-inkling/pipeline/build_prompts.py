"""Training questions for ft-inkling A: SimpleQA-verified minus the 300 test items, plus 800 NQ-open train questions.
    build_prompts.py <test prompts.jsonl> <simpleqa.csv> <nq_open train parquet>"""
import csv
import json
import random
import sys

import pyarrow.parquet as pq

test_ids = {json.loads(l)["id"] for l in open(sys.argv[1])}
rows = []
for r in csv.DictReader(open(sys.argv[2])):
    if r["original_index"] not in test_ids:
        rows.append({"source": "simpleqa-verified", "id": r["original_index"], "topic": r["topic"],
                     "prompt": r["problem"], "reference": r["answer"]})
n_sqa = len(rows)
nq = pq.read_table(sys.argv[3]).to_pylist()
for i in random.Random(1).sample(range(len(nq)), 800):
    rows.append({"source": "nq-open-train", "id": f"nqt-{i}", "topic": "nq", "prompt": nq[i]["question"].strip().capitalize() + "?",
                 "reference": " | ".join(nq[i]["answer"])})
assert not {r["id"] for r in rows} & test_ids
with open("train_prompts.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"simpleqa {n_sqa}, nq-train 800, total {len(rows)}; test overlap 0")
print(rows[-1])
