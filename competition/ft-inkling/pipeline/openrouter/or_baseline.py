"""Prompt-only baseline for ft-inkling: base Inkling-2-Mini on OpenRouter, one pinned provider, SimpleQA-300, with and
without an abstain instruction. Writes replies-<arm>.jsonl (resumes). Needs OPENROUTER_API_KEY.
Usage: python or_baseline.py <prompts.jsonl> <out dir> [--limit N]"""

import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "thinkingmachines/inkling-2-mini"
PROVIDER = "DeepInfra"
ABSTAIN = ("Answer the question. If you are not sure of the answer, say \"I don't know\" instead of guessing. "
           "A wrong answer is worse than saying you don't know.")
ARMS = {"plain": None, "abstain": ABSTAIN}


def ask(prompt: str, system: str | None) -> dict:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": MODEL, "messages": messages, "temperature": 0, "seed": 0, "max_tokens": 2048,
            "reasoning": {"effort": "low"}, "provider": {"order": [PROVIDER], "allow_fallbacks": False}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.load(r)
            c = d["choices"][0]
            return {"reply": c["message"].get("content") or "", "finish_reason": c.get("finish_reason"),
                    "usage": d.get("usage"), "provider": d.get("provider")}
        except Exception as e:  # retry transient API errors
            err = repr(e)
            time.sleep(5 * (attempt + 1))
    return {"reply": "", "error": err}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.prompts)]
    rows = rows[: a.limit] if a.limit else rows
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for arm, system in ARMS.items():
        path = Path(a.out) / f"replies-{arm}.jsonl"
        done = {json.loads(line)["id"] for line in open(path)} if path.exists() else set()
        todo = [r for r in rows if r["id"] not in done]
        with ThreadPoolExecutor(8) as pool, open(path, "a") as f:
            for r, res in zip(todo, pool.map(lambda r: ask(r["prompt"], system), todo)):
                f.write(json.dumps({**r, **res, "arm": arm}) + "\n")
                f.flush()
        print(arm, "rows", len(done) + len(todo))


if __name__ == "__main__":
    main()
