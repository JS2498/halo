"""JSON-lines results that an interrupted run resumes: one row per task, mode and sample."""

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def row_key(row: dict) -> tuple:
    return row["task_id"], row["mode"], row["sample"]


def read_rows(path: Path) -> dict[tuple, dict]:
    """The rows of ``path`` by key, a later row replacing an earlier one; empty for a missing file."""
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {row_key(row): row for row in rows}


def run_missing(
    path: Path,
    jobs: list[dict],
    work: Callable[[dict], dict],
    workers: int,
    is_done: Callable[[dict], bool] = lambda row: True,
) -> dict[tuple, dict]:
    """Runs ``work`` on every job without a row ``is_done`` accepts and appends each row as it finishes."""
    rows = read_rows(path)
    missing = [job for job in jobs if row_key(job) not in rows or not is_done(rows[row_key(job)])]
    with ThreadPoolExecutor(max_workers=workers) as pool, open(path, "a", encoding="utf-8") as sink:
        for future in as_completed([pool.submit(work, job) for job in missing]):
            row = future.result()
            rows[row_key(row)] = row
            sink.write(json.dumps(row) + "\n")
            sink.flush()
    return rows
