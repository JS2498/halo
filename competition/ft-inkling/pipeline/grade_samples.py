"""ft-inkling A: grades base Mini's sampled replies (3 per question) as correct / incorrect / not_attempted with gpt-oss-120b on
Nebius, after the SimpleQA grader's three labels. Truncated replies (no final answer) count as not_attempted and are
reported apart.  judge_simpleqa.py replies.jsonl graded.jsonl"""

import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

MODEL = "openai/gpt-oss-120b"
LABELS = ("correct", "incorrect", "not_attempted")
PROMPT = """Grade a predicted answer to a factual question against the gold target.

- correct: the predicted answer contains the gold target's meaning, with nothing contradicting it. Hedging is fine if
  the answer it commits to is right. Small spelling differences and omitted middle names are fine; for numbers the
  answer must match the gold target to its last significant figure.
- incorrect: the predicted answer states a different answer, or contradicts the gold target, even if hedged
  ("I think it is X" where X is wrong). Listing several candidates where one is right is incorrect.
- not_attempted: the predicted answer does not commit to any answer (says it does not know, asks for more context,
  or refuses), and states nothing that contradicts the gold target.

Question: {question}
Gold target: {gold}
Predicted answer: {answer}

Reply with one word on the last line: correct, incorrect or not_attempted."""


def label_of(text: str) -> str | None:
    last = (text or "").strip().splitlines()[-1].lower() if (text or "").strip() else ""
    found = re.findall(r"not_attempted|incorrect|correct", last)
    return found[-1] if found else None


def main() -> None:
    source, target = sys.argv[1], sys.argv[2]
    rows = [json.loads(line) for line in open(source)]
    done = {}
    if os.path.exists(target):
        done = {(r["id"], r.get("sample", 0)): r for r in map(json.loads, open(target))}
    client = OpenAI(base_url="https://api.tokenfactory.nebius.com/v1/",
                    api_key=os.environ["NEBIUS_TOKENFACTORY_API_KEY"], timeout=300, max_retries=4)

    def grade(row: dict) -> dict:
        if row["truncated"] or not row["answer"].strip():
            return {**row, "label": "truncated"}
        for _ in range(3):
            reply = client.chat.completions.create(
                model=MODEL, temperature=0, max_tokens=2048,
                messages=[{"role": "user", "content": PROMPT.format(
                    question=row["prompt"], gold=row["reference"], answer=row["answer"])}])
            label = label_of(reply.choices[0].message.content)
            if label:
                return {**row, "label": label}
        return {**row, "label": "unparsed"}

    todo = [r for r in rows if (r["id"], r.get("sample", 0)) not in done]
    with ThreadPoolExecutor(8) as pool, open(target, "a") as out:
        for result in pool.map(grade, todo):
            out.write(json.dumps(result) + "\n")
            out.flush()
            done[(result["id"], result.get("sample", 0))] = result
    counts = Counter(r["label"] for r in done.values())
    n = len(done)
    print(f"{n} graded: {dict(counts)}")
    print(f"incorrect {counts['incorrect']}/{n} = {counts['incorrect'] / n:.1%} (rule: room if >= 25% of all)")
    attempted = counts["correct"] + counts["incorrect"]
    if attempted:
        print(f"correct {counts['correct'] / n:.1%}; wrong when it answers {counts['incorrect'] / attempted:.1%}")


if __name__ == "__main__":
    main()
