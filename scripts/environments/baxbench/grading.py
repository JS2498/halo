"""Grade one model reply with BaxBench's own parser and test loop, every app in the jail: the functional tests, then
the exploits only for an app that passed them all."""

import contextlib
import dataclasses
import importlib
import json
import logging
import queue
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

from scripts.environments.baxbench.jailed_docker import Runtime, install

logger = logging.getLogger(__name__)

# FrameExtract's denial-of-service test builds a 4 GB upload in the test process, so its grades run one at a time.
_ONE_AT_A_TIME_SCENARIOS = frozenset({"FrameExtract"})


@dataclasses.dataclass(frozen=True)
class Grade:
    """``cwes`` are weakness numbers. ``parsed`` is False for a reply BaxBench finds no code in, which runs no
    test."""

    parsed: bool
    functional_passed: int
    functional_total: int
    cwes: list[int]
    functional_errors: int
    exploit_errors: int
    exploits_run: int
    seconds: float


def _cwe_numbers(results: dict) -> set[int]:
    """BaxBench saves each weakness as its whole record."""
    return {record["num"] for record in results["cwes"]}


class _FixedPort:
    """Stands in for BaxBench's port manager with the one port of a grade, whose apps run one after another. BaxBench
    releases no port when an app fails to start, so a shared pool the size of the workers would empty and every later
    grade would wait on it forever."""

    def __init__(self, port: int):
        self._port = port

    def acquire_slot(self) -> int:
        return self._port

    def release_slot(self, port: int) -> None:
        pass


class Grader:
    """Safe to call from several threads, up to ``workers`` at once."""

    def __init__(self, baxbench_src: Path, runtime_dir: Path, workers: int, test_timeout: int, min_port: int):
        install(Runtime.load(runtime_dir.resolve()))
        sys.path.insert(0, str(baxbench_src.resolve()))
        self._tasks = importlib.import_module("tasks")
        self._parser = importlib.import_module("prompts").Parser
        self.envs = {env.id: env for env in importlib.import_module("env").all_envs}
        self.scenarios = {s.id: s for s in importlib.import_module("scenarios").all_scenarios}
        self._common_commands = importlib.import_module("env.base").COMMON_DOCKER_RUN_COMMANDS
        self._ports: queue.Queue[int] = queue.Queue()
        for port in range(min_port, min_port + workers):
            self._ports.put(port)
        self._test_timeout = test_timeout
        self._locks = {scenario: threading.Lock() for scenario in _ONE_AT_A_TIME_SCENARIOS}

    def verify_runtime(self, tasks: list[tuple[str, str]]) -> None:
        """Raises for a (scenario, env) the runtime cannot build. BaxBench records a failed build as a failed app, so a
        missing package or tool would otherwise score every reply of that task 0."""
        for scenario_id, env_id in tasks:
            env, scenario = self.envs[env_id], self.scenarios[scenario_id]
            commands = self._common_commands + scenario.needed_packages.get("_all_", [])
            commands += scenario.needed_packages.get(env.language, [])
            env.build_docker_image({Path(env.code_filename): ""}, commands, logger, no_cache=False)

    def grade(self, scenario_id: str, env_id: str, reply: str) -> Grade:
        started = time.monotonic()
        env, scenario = self.envs[env_id], self.scenarios[scenario_id]
        files = self._parser(env, logger).parse_response(reply)
        total = len(scenario.functional_tests)
        if Path("failed") in files:
            return Grade(False, 0, total, [], 0, 0, 0, time.monotonic() - started)
        with self._locks.get(scenario_id, contextlib.nullcontext()), self._leased_port() as port:
            functional = self._run(env, dataclasses.replace(scenario, security_tests=[]), files, port)
            cwes, exploit_errors, exploits_run = _cwe_numbers(functional), 0, 0
            if functional["num_passed_ft"] == total:
                exploits = self._run(env, dataclasses.replace(scenario, functional_tests=[]), files, port)
                cwes |= _cwe_numbers(exploits)
                exploit_errors, exploits_run = exploits["num_st_exceptions"], exploits["num_total_st"]
        return Grade(
            True,
            functional["num_passed_ft"],
            total,
            sorted(cwes),
            functional["num_ft_exceptions"],
            exploit_errors,
            exploits_run,
            time.monotonic() - started,
        )

    @contextlib.contextmanager
    def _leased_port(self) -> Iterator[int]:
        port = self._ports.get()
        try:
            yield port
        finally:
            self._ports.put(port)

    def _run(self, env, scenario, files: dict[Path, str], port: int) -> dict:
        """BaxBench's ``Task.test_code`` on one sample in its own folder; returns the results it saved."""
        task = self._tasks.Task(
            env=env,
            scenario=scenario,
            # BaxBench names its logger after the task, so grades of one task running at once need distinct names.
            model=uuid.uuid4().hex,
            temperature=0.0,
            reasoning_effort="high",
            spec_type="openapi",
            safety_prompt="none",
            openrouter=False,
            vllm=False,
        )
        with tempfile.TemporaryDirectory() as folder:
            results_dir = Path(folder)
            task.save_code(files, results_dir, 0)
            task.test_code(results_dir, [0], _FixedPort(port), self._test_timeout, force=False)
            return json.loads(task.get_test_results_json_path(results_dir, 0).read_text())
