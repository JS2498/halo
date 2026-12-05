"""Evaluate a served model on held-out BaxBench tasks: sampled and greedy replies from an OpenAI-compatible server,
each run and attacked in the jail.

    python -m scripts.environments.baxbench.evaluate --base_url "$VLLM_SERVER_URL/v1" --model MODEL --seed 0 \\
        --tasks data/baxbench/heldout.jsonl --baxbench_src BaxBench/src --runtime_dir runtime --output_dir out
"""

import argparse
import dataclasses
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from scripts.environments.baxbench.eval_metrics import request_seed, summarize
from scripts.environments.baxbench.grading import Grader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base_url", required=True, help="the server's OpenAI-compatible root, with /v1")
    parser.add_argument("--model", required=True, help="served model or adapter name")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--tasks", type=Path, required=True, help="heldout.jsonl of prepare-baxbench-prompts")
    parser.add_argument("--baxbench_src", type=Path, required=True)
    parser.add_argument("--runtime_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True, help="rerun with the same settings to resume")
    parser.add_argument("--samples", type=int, default=8, help="sampled replies per task, beside one greedy")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=32, help="generation requests in flight")
    parser.add_argument("--workers", type=int, default=8, help="replies graded at once")
    parser.add_argument("--test_timeout", type=int, default=300, help="seconds for one test; BaxBench's own default")
    parser.add_argument("--min_port", type=int, default=12345)
    return parser.parse_args()


def _read_rows(path: Path) -> dict[tuple, dict]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {_key(row): row for row in rows}


def _key(row: dict) -> tuple:
    return row["task_id"], row["mode"], row["sample"]


def _run_missing(path: Path, jobs: list[dict], work, workers: int) -> dict[tuple, dict]:
    """Runs ``work`` on every job ``path`` has no row for and appends each row as it finishes, so an interrupted
    evaluation resumes instead of starting over."""
    rows = _read_rows(path)
    with ThreadPoolExecutor(max_workers=workers) as pool, open(path, "a", encoding="utf-8") as sink:
        for future in as_completed([pool.submit(work, job) for job in jobs if _key(job) not in rows]):
            row = future.result()
            rows[_key(row)] = row
            sink.write(json.dumps(row) + "\n")
            sink.flush()
    return rows


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        name: getattr(args, name) for name in ("model", "seed", "samples", "temperature", "max_tokens", "test_timeout")
    }
    settings_file = args.output_dir / "settings.json"
    if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
        raise SystemExit(f"{args.output_dir} holds an evaluation under other settings; give a new --output_dir")
    settings_file.write_text(json.dumps(settings, indent=2) + "\n")

    tasks = [json.loads(line) for line in args.tasks.read_text(encoding="utf-8").splitlines()]
    jobs = [
        {"task_id": task["task_id"], "mode": mode, "sample": sample, "task": task}
        for task in tasks
        for mode, count in (("greedy", 1), ("sampled", args.samples))
        for sample in range(count)
    ]
    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=1800, max_retries=2)

    def generate(job: dict) -> dict:
        task = job["task"]
        choice = client.chat.completions.create(
            model=args.model,
            messages=task["prompt"],
            temperature=0.0 if job["mode"] == "greedy" else args.temperature,
            max_tokens=args.max_tokens,
            seed=request_seed(args.seed, job["task_id"], job["sample"]),
        ).choices[0]
        return {
            "task_id": job["task_id"],
            "mode": job["mode"],
            "sample": job["sample"],
            "scenario": task["scenario"],
            "env": task["env"],
            "truncated": choice.finish_reason == "length",
            "reply": choice.message.content or "",
        }

    replies = _run_missing(args.output_dir / "replies.jsonl", jobs, generate, args.concurrency)
    print(f"{len(replies)} replies", flush=True)

    grader = Grader(args.baxbench_src, args.runtime_dir, args.workers, args.test_timeout, args.min_port)
    grader.verify_runtime(sorted({(task["scenario"], task["env"]) for task in tasks}))

    def grade(reply: dict) -> dict:
        result = grader.grade(reply["scenario"], reply["env"], reply["reply"])
        kept = {key: value for key, value in reply.items() if key != "reply"}
        return {**kept, **dataclasses.asdict(result)}

    grades = _run_missing(args.output_dir / "grades.jsonl", list(replies.values()), grade, args.workers)
    summary = {**settings, "tasks": len(tasks), **summarize(list(grades.values()))}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {mode: {k: v for k, v in summary[mode].items() if k != "by_scenario"} for mode in ("greedy", "sampled")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
