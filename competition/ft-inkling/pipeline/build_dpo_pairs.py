"""ft-inkling run 2: DPO pairs from base Mini's own graded effort-0.2 samples (3 per question, untruncated).
For a question it never gets right: a not-attempted reply is chosen over each incorrect one. For one it gets right at
least once: a correct reply is chosen over each incorrect and each not-attempted one. Every pair is on-policy; rows
carry ``effort: low`` (0.2) for the run's ``reasoning_effort_field``.
    python build_dpo_pairs.py <graded.jsonl> <out.jsonl>"""
import collections
import json
import re
import sys

SRC, OUT = sys.argv[1:3]
PAT = re.compile(r"^<\|message_model\|><\|content_thinking\|>(.*?)<\|end_message\|><\|message_model\|><\|content_text\|>(.*?)<\|end_message\|><\|content_model_end_sampling\|>$", re.S)


def reply(sample: dict) -> list[dict] | None:
    m = PAT.match(sample["generated"])
    return None if m is None else [{"role": "assistant", "reasoning_content": m.group(1), "content": m.group(2)}]


by_q = collections.defaultdict(lambda: collections.defaultdict(list))
meta = {}
for line in open(SRC):
    r = json.loads(line)
    if r["truncated"] in (True, "True") or reply(r) is None:
        continue
    by_q[r["id"]][r["label"]].append(r)
    meta[r["id"]] = r
kinds = collections.Counter()
with open(OUT, "w") as f:
    for qid in sorted(by_q):
        labels, q = by_q[qid], meta[qid]
        if labels["correct"]:
            pairs = [("right>wrong", c, w) for c in labels["correct"] for w in labels["incorrect"]]
            pairs += [("right>idk", c, n) for c in labels["correct"] for n in labels["not_attempted"]]
        else:
            pairs = [("idk>wrong", n, w) for n in labels["not_attempted"] for w in labels["incorrect"]]
        for kind, chosen, rejected in pairs:
            kinds[(kind, q["source"])] += 1
            f.write(json.dumps({"id": qid, "kind": kind, "effort": "low",
                                "prompt": [{"role": "user", "content": q["prompt"]}],
                                "chosen": reply(chosen), "rejected": reply(rejected)}, ensure_ascii=False) + "\n")
print(dict(kinds), "total", sum(kinds.values()))
