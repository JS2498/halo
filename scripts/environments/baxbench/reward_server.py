"""Serve the BaxBench execution reward to a ``reward_model`` term of Halo's online GRPO, on the trainer's host:

    python -m scripts.environments.baxbench.reward_server --baxbench_src BaxBench/src --runtime_dir runtime \\
        --log_file grades.jsonl

No model is served: each request's reply is run and attacked in the jail, and every grade is appended to
``--log_file``."""

import argparse
import dataclasses
import json
import logging
import threading
from pathlib import Path

from datasets import load_dataset

from scripts.before_training.prepare_baxbench_prompts import DATASET, user_prompt
from scripts.environments.baxbench.execution_reward import build_server, score_reply
from scripts.environments.baxbench.grading import Grader

logger = logging.getLogger(__name__)

_LANGUAGES = ("python", "javascript")


def load_task_prompts() -> dict[str, tuple[str, str]]:
    """The user message of every single-file Python and JavaScript task, mapped to its (scenario, env)."""
    return {
        user_prompt(task): (task["scenario_id"], task["env_id"])
        for task in load_dataset(DATASET, split="test")
        if not task["env_multifile"] and task["env_language"].lower() in _LANGUAGES
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baxbench_src", type=Path, required=True, help="BaxBench's src directory")
    parser.add_argument("--runtime_dir", type=Path, required=True, help="made by prepare_runtime.py")
    parser.add_argument("--log_file", type=Path, required=True, help="one JSON line per grade, appended")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8300)
    parser.add_argument("--workers", type=int, default=4, help="replies graded at once")
    parser.add_argument("--test_timeout", type=int, default=120, help="seconds for one BaxBench test")
    parser.add_argument("--min_port", type=int, default=12345, help="first port the graded apps listen on")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")

    prompts = load_task_prompts()
    grader = Grader(args.baxbench_src, args.runtime_dir, args.workers, args.test_timeout, args.min_port)
    grader.verify_runtime(list(prompts.values()))
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()

    def grade(scenario: str, env: str, reply: str) -> float:
        result = grader.grade(scenario, env, reply)
        score = score_reply(result.functional_passed, result.functional_total, result.cwes, result.exploit_errors)
        row = {"scenario": scenario, "env": env, "score": score, **dataclasses.asdict(result), "reply": reply}
        with write_lock, open(args.log_file, "a", encoding="utf-8") as sink:
            sink.write(json.dumps(row) + "\n")
        return score

    server = build_server((args.host, args.port), prompts, grade, args.workers)
    print(f"{len(prompts)} tasks; serving on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
