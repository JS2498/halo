"""ft-inkling A SFT targets: base Mini's own effort-0.2 replies, graded. Answer: questions right in >= 2 of 3 samples,
target = shortest correct reply. Abstain: questions right in 0 of 3 with an untruncated not-attempted reply, target =
its shortest one; 150 NQ + 150 SimpleQA so abstention is not keyed to the question source. 1-of-3 questions dropped."""
import collections
import json
import random
import re
import sys

SRC, OUT = sys.argv[1], sys.argv[2]  # graded effort-0.2 samples (3 per question), targets.jsonl to write
PAT = re.compile(r"^<\|message_model\|><\|content_thinking\|>(.*?)<\|end_message\|><\|message_model\|><\|content_text\|>(.*?)<\|end_message\|><\|content_model_end_sampling\|>$", re.S)

by_q = collections.defaultdict(list)
for line in open(SRC):
    r = json.loads(line)
    by_q[r["id"]].append(r)

def parse(r):
    m = PAT.match(r["generated"])
    return None if m is None else (m.group(1), m.group(2))

answer, abstain, skipped = [], {"nq-open-train": [], "simpleqa-verified": []}, collections.Counter()
for qid, rs in sorted(by_q.items()):
    n_right = sum(r["label"] == "correct" for r in rs)
    if n_right >= 2:
        pool, kind = [r for r in rs if r["label"] == "correct" and not r["truncated"]], "answer"
    elif n_right == 0:
        pool, kind = [r for r in rs if r["label"] == "not_attempted" and not r["truncated"]], "abstain"
    else:
        skipped["one_of_three"] += 1
        continue
    pool = [r for r in sorted(pool, key=lambda r: r["tokens"]) if parse(r)]
    if not pool:
        skipped[f"{kind}_no_target"] += 1
        continue
    r = pool[0]
    thinking, text = parse(r)
    row = {"id": qid, "source": r["source"], "kind": kind, "tokens": r["tokens"], "effort": "low",
           "messages": [{"role": "user", "content": r["prompt"]},
                        {"role": "assistant", "reasoning_content": thinking, "content": text}]}
    (answer.append(row) if kind == "answer" else abstain[r["source"]].append(row))

rng = random.Random(0)
picked = answer + [x for src in sorted(abstain) for x in rng.sample(abstain[src], min(150, len(abstain[src])))]
rng.shuffle(picked)
with open(OUT, "w") as f:
    for row in picked:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
c = collections.Counter((x["kind"], x["source"]) for x in picked)
print(dict(c), "total", len(picked), "skipped", dict(skipped))
toks = sorted(x["tokens"] for x in picked)
print("target tokens median", toks[len(toks) // 2], "max", toks[-1], "sum", sum(toks))
