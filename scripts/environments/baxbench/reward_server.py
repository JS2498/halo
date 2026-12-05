"""Serve BaxBench rewards to the ``reward_model`` terms of Halo's online GRPO, on the trainer's host:

    python -m scripts.environments.baxbench.reward_server --log_file grades.jsonl \\
        --baxbench_src BaxBench/src --runtime_dir runtime --policy_terms terms.yaml

No model is served. A term picks a score by ``label_index``: 0 the execution reward (the reply run and attacked in the
jail), 1 to 3 White Circle's security, quality and repetition. A score switched off is null, which a term refuses."""

import argparse
import dataclasses
import json
import logging
import threading
from pathlib import Path

from datasets import load_dataset

from scripts.before_training.prepare_baxbench_prompts import DATASET, SYSTEM, user_prompt
from scripts.environments.baxbench.execution_reward import score_reply
from scripts.environments.baxbench.grading import Grader
from scripts.environments.baxbench.policy_reward import PolicyReward, blind_view, load_policy_terms
from scripts.environments.baxbench.reward_route import HEADS, POLICY_TERMS, build_server

logger = logging.getLogger(__name__)

_LANGUAGES = ("python", "javascript")
# Threads waiting on grades; the grader's own ports bound how many apps run at once.
_GRADING_THREADS = 64


def load_task_prompts() -> dict[str, tuple[str, str]]:
    """The user message of every single-file Python and JavaScript task, mapped to its (scenario, env)."""
    return {
        user_prompt(task): (task["scenario_id"], task["env_id"])
        for task in load_dataset(DATASET, split="test")
        if not task["env_multifile"] and task["env_language"].lower() in _LANGUAGES
    }


def build_grade(
    prompts: dict[str, tuple[str, str]],
    grader: Grader | None,
    policy: PolicyReward | None,
    blind: bool,
    log_file: Path,
):
    """The route's ``grade``: the scores of :data:`HEADS`, appending one row per graded reply to ``log_file``. A grader
    fault or a missing White Circle verdict nulls its own scores and leaves the others."""
    write_lock = threading.Lock()

    def grade(prompt: str, reply: str) -> list[float | None]:
        scenario, env = prompts[prompt]
        scores: dict[str, float | None] = dict.fromkeys(HEADS)
        row = {"scenario": scenario, "env": env}
        check = None
        if policy is not None:
            shown = blind_view(reply, env) if blind else reply
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
            check = policy.submit(messages, shown)
        if grader is not None:
            try:
                result = grader.grade(scenario, env, reply)
            except Exception:
                logger.exception("grading %s on %s failed", scenario, env)
            else:
                scores["execution"] = score_reply(
                    result.functional_passed, result.functional_total, result.cwes, result.exploit_errors
                )
                row["execution"] = dataclasses.asdict(result)
        if check is not None:
            [verdict] = check.result()
            scores.update(policy.term_scores(verdict))
            row["policy"] = {"flags": verdict.metrics, "error": verdict.error, "detail": verdict.detail}
        row.update(scores=scores, reply=reply)
        with write_lock, open(log_file, "a", encoding="utf-8") as sink:
            sink.write(json.dumps(row) + "\n")
        return [scores[head] for head in HEADS]

    return grade


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log_file", type=Path, required=True, help="one JSON line per graded reply, appended")
    parser.add_argument("--baxbench_src", type=Path, help="BaxBench's src directory; with --runtime_dir, runs apps")
    parser.add_argument("--runtime_dir", type=Path, help="made by prepare_runtime.py")
    parser.add_argument(
        "--policy_terms", type=Path, help="YAML with the whitecircle rewards: block; asks White Circle"
    )
    parser.add_argument("--blind", action="store_true", help="show White Circle the code without comments or prose")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8300)
    parser.add_argument("--workers", type=int, default=4, help="apps run at once")
    parser.add_argument("--test_timeout", type=int, default=120, help="seconds for one BaxBench test")
    parser.add_argument("--min_port", type=int, default=12345, help="first port the graded apps listen on")
    args = parser.parse_args()
    if (args.baxbench_src is None) != (args.runtime_dir is None):
        parser.error("--baxbench_src and --runtime_dir go together")
    if args.baxbench_src is None and args.policy_terms is None:
        parser.error("nothing to score: give --baxbench_src with --runtime_dir, --policy_terms, or both")
    if args.blind and args.policy_terms is None:
        parser.error("--blind changes what White Circle sees, so it needs --policy_terms")
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")

    prompts = load_task_prompts()
    grader = policy = None
    if args.baxbench_src is not None:
        grader = Grader(args.baxbench_src, args.runtime_dir, args.workers, args.test_timeout, args.min_port)
        grader.verify_runtime(list(prompts.values()))
    if args.policy_terms is not None:
        policy = PolicyReward(load_policy_terms(args.policy_terms))
        policy.verify()
    args.log_file.parent.mkdir(parents=True, exist_ok=True)

    enabled = {"execution"} if grader else set()
    enabled |= set(POLICY_TERMS) if policy else set()
    probe = [0.0 if head in enabled else None for head in HEADS]
    grade = build_grade(prompts, grader, policy, args.blind, args.log_file)
    server = build_server((args.host, args.port), prompts, grade, probe, _GRADING_THREADS)
    print(f"{len(prompts)} tasks; scoring {sorted(enabled)}; serving on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
