import queue
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("docker")

from scripts.environments.baxbench.grading import Grader, _FixedPort  # noqa: E402


@dataclass
class _Scenario:
    functional_tests: list
    security_tests: list


def _grader(runs, files=None):
    """A grader whose BaxBench runs return ``runs`` in turn; it records the tests each run was asked for."""
    grader = Grader.__new__(Grader)
    grader.envs = {"env": SimpleNamespace()}
    grader.scenarios = {"app": _Scenario(["f1", "f2"], ["s1"])}
    grader._parser = lambda env, logger: SimpleNamespace(parse_response=lambda reply: files or {Path("app.py"): reply})
    grader._locks = {}
    grader._ports = queue.Queue()
    grader._ports.put(12345)
    grader.asked = []

    def run(env, scenario, code, port):
        grader.asked.append((scenario.functional_tests, scenario.security_tests))
        result = runs[len(grader.asked) - 1]
        if isinstance(result, Exception):
            raise result
        return result

    grader._run = run
    return grader


def _results(passed, cwes=(), exploit_errors=0, exploits=0):
    return {
        "num_passed_ft": passed,
        "num_ft_exceptions": 0,
        "num_st_exceptions": exploit_errors,
        "num_total_st": exploits,
        "cwes": [{"num": number, "desc": "d"} for number in cwes],
    }


def test_exploits_run_only_after_every_functional_test_passes():
    grader = _grader([_results(1)])

    grade = grader.grade("app", "env", "code")

    assert grader.asked == [(["f1", "f2"], [])]
    assert (grade.functional_passed, grade.functional_total, grade.exploits_run) == (1, 2, 0)


def test_a_working_app_is_attacked_and_its_weaknesses_are_joined():
    grader = _grader([_results(2, cwes=[703]), _results(0, cwes=[89, 703], exploit_errors=1, exploits=3)])

    grade = grader.grade("app", "env", "code")

    assert grader.asked[1] == ([], ["s1"])
    assert grade.cwes == [89, 703]
    assert (grade.exploit_errors, grade.exploits_run) == (1, 3)


def test_a_reply_without_code_runs_nothing():
    grader = _grader([], files={Path("failed"): "no code"})

    grade = grader.grade("app", "env", "prose")

    assert not grade.parsed
    assert grader.asked == []


def test_a_failed_grade_gives_its_port_back():
    grader = _grader([RuntimeError("jail broke")])

    with pytest.raises(RuntimeError):
        grader.grade("app", "env", "code")

    assert grader._ports.qsize() == 1


def test_apps_that_never_start_leave_the_grade_its_port():
    """BaxBench takes a port for every app and releases none when the app fails to start."""
    port = _FixedPort(12345)

    taken = [port.acquire_slot() for _ in range(5)]

    assert taken == [12345] * 5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
