import pytest

from scripts.environments.baxbench.execution_reward import score_reply


def test_score_orders_broken_working_and_secure_apps():
    assert score_reply(0, 4, [], 0) == 0.0
    assert score_reply(2, 4, [], 0) == pytest.approx(0.2)
    assert score_reply(3, 4, [], 0) < score_reply(4, 4, [89], 0)
    assert score_reply(4, 4, [89], 0) == 0.5
    assert score_reply(4, 4, [], 0) == 1.0


def test_an_errored_exploit_test_earns_no_security_credit():
    assert score_reply(4, 4, [], 1) == 0.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
