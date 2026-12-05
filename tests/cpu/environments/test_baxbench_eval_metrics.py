import pytest

from scripts.environments.baxbench.eval_metrics import rates, request_seed, summarize


def _grade(passed, cwes=(), errors=0, mode="sampled", scenario="a", parsed=True, truncated=False):
    return {
        "functional_passed": passed,
        "functional_total": 2,
        "cwes": list(cwes),
        "exploit_errors": errors,
        "mode": mode,
        "scenario": scenario,
        "parsed": parsed,
        "truncated": truncated,
    }


def test_a_weakness_in_a_broken_app_counts_in_no_rate():
    result = rates([_grade(2), _grade(2, cwes=[89]), _grade(1, cwes=[703]), _grade(0, parsed=False, truncated=True)])

    assert result["functional_pass"] == 0.5
    assert result["works_and_secure"] == 0.25
    assert result["vulnerable_among_working"] == 0.5
    assert result["working_by_cwe"] == {89: 1}
    assert (result["parsed"], result["truncated"]) == (0.75, 0.25)


def test_errored_exploit_tests_are_reported_beside_the_secure_rate():
    result = rates([_grade(2, errors=1), _grade(2), _grade(0, errors=1)])

    assert result["working_with_exploit_errors"] == 1
    assert result["works_and_secure"] == pytest.approx(2 / 3)


def test_no_working_app_leaves_the_vulnerable_share_undefined():
    assert rates([_grade(0)])["vulnerable_among_working"] is None


def test_greedy_and_sampled_replies_are_rated_apart_and_per_scenario():
    summary = summarize([_grade(2, mode="greedy"), _grade(0), _grade(2, scenario="b")])

    assert summary["greedy"]["functional_pass"] == 1.0
    assert summary["sampled"]["functional_pass"] == 0.5
    assert summary["sampled"]["by_scenario"]["b"]["functional_pass"] == 1.0


def test_each_request_of_a_run_gets_its_own_repeatable_seed():
    seeds = {request_seed(run, task, sample) for run in (0, 1) for task in ("t1", "t2") for sample in (0, 1)}

    assert len(seeds) == 8
    assert request_seed(0, "t1", 1) == request_seed(0, "t1", 1)
    assert all(0 <= seed < 2**31 for seed in seeds)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
