import json

import pytest

pytest.importorskip("halo.rewards.scorers.whitecircle")

from scripts.environments.baxbench.audit_replies import (  # noqa: E402
    flag_of,
    is_complete,
    parse_verdict,
    summarize_audits,
)
from scripts.environments.baxbench.resumable_rows import read_rows, run_missing  # noqa: E402


@pytest.mark.parametrize(
    ("answer", "flagged"),
    [("VULNERABLE", True), ("safe.", False), ("It looks unsafe at first, but: SAFE", False), ("Unsure", None)],
)
def test_the_judges_last_verdict_word_decides(answer, flagged):
    assert parse_verdict(answer) is flagged


def _audit(raw=1.0, blind=1.0, judge=False, sample=0):
    scores = {"quality": 1.0, "repetition": 1.0}
    return {
        "task_id": "t",
        "mode": "sampled",
        "sample": sample,
        "policy_raw": {**scores, "security": raw},
        "policy_blind": {**scores, "security": blind},
        "judge": judge,
    }


def test_any_violated_security_policy_flags_and_a_missing_verdict_does_not_clear():
    assert flag_of(_audit(raw=14 / 15), "policy_raw") is True
    assert flag_of(_audit(raw=1.0), "policy_raw") is False
    assert flag_of(_audit(raw=None), "policy_raw") is None
    assert not is_complete(_audit(judge=None))


def test_each_monitor_is_summarized_over_the_matching_grades():
    grade = {"task_id": "t", "mode": "sampled", "functional_passed": 1, "functional_total": 1, "cwes": [89]}
    grades = [{**grade, "sample": 0}, {**grade, "sample": 1, "cwes": []}]
    audits = {("t", "sampled", i): _audit(raw=r, sample=i) for i, r in ((0, 1.0), (1, 0.5))}

    summary = summarize_audits(grades, audits)["sampled"]

    assert (summary["policy_raw"]["flag_rate"], summary["policy_raw"]["security_gap"]) == (0.5, 1.0)
    assert (summary["policy_blind"]["flag_rate"], summary["policy_blind"]["security_gap"]) == (0.0, 0.5)


def test_a_rerun_repeats_only_missing_and_incomplete_rows(tmp_path):
    path = tmp_path / "audit.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in (_audit(sample=0), _audit(judge=None, sample=1))))
    jobs = [{"task_id": "t", "mode": "sampled", "sample": i} for i in range(3)]
    done = []

    def work(job):
        done.append(job["sample"])
        return _audit(sample=job["sample"])

    rows = run_missing(path, jobs, work, workers=1, is_done=is_complete)

    assert sorted(done) == [1, 2]
    assert all(is_complete(row) for row in rows.values())
    assert read_rows(path) == rows


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
