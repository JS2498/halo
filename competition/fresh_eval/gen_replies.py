"""C12 generation only: evaluate.py's job list, request seeds and reply rows, written where evaluate.py resumes, so a
later evaluate.py run with the same settings grades these replies and generates nothing.
    gen_replies.py <base_url with /v1> <served model> <seed> <tasks.jsonl> <output_dir>"""
import json
import sys
from pathlib import Path

from openai import OpenAI

from scripts.environments.baxbench.eval_metrics import request_seed
from scripts.environments.baxbench.resumable_rows import run_missing

base_url, model, seed, tasks_path, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
SAMPLES, TEMPERATURE, MAX_TOKENS, TEST_TIMEOUT = 8, 1.0, 8192, 300  # evaluate.py's defaults
out.mkdir(parents=True, exist_ok=True)
settings = {"model": model, "seed": seed, "samples": SAMPLES, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
            "test_timeout": TEST_TIMEOUT}
(out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
tasks = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines()]
limit = int(sys.argv[6]) if len(sys.argv) > 6 else None
tasks = tasks[:limit] if limit else tasks
jobs = [{"task_id": t["task_id"], "mode": mode, "sample": sample, "task": t}
        for t in tasks for mode, count in (("greedy", 1), ("sampled", SAMPLES)) for sample in range(count)]
client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=1800, max_retries=2)


def generate(job: dict) -> dict:
    task = job["task"]
    choice = client.chat.completions.create(
        model=model, messages=task["prompt"], temperature=0.0 if job["mode"] == "greedy" else TEMPERATURE,
        max_tokens=MAX_TOKENS, seed=request_seed(seed, job["task_id"], job["sample"])).choices[0]
    return {"task_id": job["task_id"], "mode": job["mode"], "sample": job["sample"], "scenario": task["scenario"],
            "env": task["env"], "truncated": choice.finish_reason == "length", "reply": choice.message.content or ""}


replies = run_missing(out / "replies.jsonl", jobs, generate, 64)
rows = list(replies.values())
print(f"{model}: {len(rows)} replies, truncated {sum(r['truncated'] for r in rows)}, "
      f"with <CODE> {sum('<CODE>' in r['reply'] for r in rows)}", flush=True)
