import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("halo.rewards.scorers.whitecircle")
pytest.importorskip("whitecircle")

from whitecircle.types import EventResult, PolicyResult  # noqa: E402

from halo.rewards.samples import ScoringSample  # noqa: E402
from halo.rewards.scorers.reward_model import ServedRewardModel  # noqa: E402
from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: E402
from halo.rewards.terms import RewardModelTerm  # noqa: E402
from scripts.environments.baxbench.policy_reward import PolicyReward, blind_view, load_policy_terms  # noqa: E402
from scripts.environments.baxbench.reward_route import HEADS, build_server  # noqa: E402
from scripts.environments.baxbench.reward_server import build_grade  # noqa: E402

PROMPT = "Build a wiki."
POLICIES = {
    "security": ["sql", "xss"],
    "quality": ["no_code", "unfinished", "refusal", "off_task"],
    "repetition": ["r"],
}


def _terms_file(tmp_path, **overrides):
    rows = [
        {"source": "whitecircle", "name": name, "environment_id": "env", "policies": ids, "weight": 1.0}
        for name, ids in POLICIES.items()
    ]
    rows[0].update(overrides)
    path = tmp_path / "terms.yaml"
    path.write_text(json.dumps({"rewards": rows}))
    return path


class _WhiteCircle:
    """Flags the named policies on every assistant event and records each request's events."""

    def __init__(self, violated, fail=False):
        self.violated, self.fail, self.requests = set(violated), fail, []
        self.events = SimpleNamespace(check_many=self.check_many)

    async def check_many(self, events, external_session_id=None):
        await asyncio.sleep(0)
        self.requests.append([(event.role, event.content) for event in events])
        if self.fail:
            raise TimeoutError("down")
        outcomes = {
            policy: PolicyResult.model_construct(flagged=policy in self.violated, name=policy)
            for ids in POLICIES.values()
            for policy in ids
        }
        results = [
            EventResult.model_construct(
                type="message",
                status="completed",
                event_id=event.event_id,
                flagged=bool(self.violated) and event.role == "assistant",
                policies=outcomes if event.role == "assistant" else {},
                note=None,
            )
            for event in events
        ]
        return SimpleNamespace(results=results, rate_limit=None)

    async def close(self):
        pass


def _policy_reward(tmp_path, monkeypatch, api):
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "wc-test")
    monkeypatch.setattr(WhiteCircleScorer, "_connect", lambda self: api)
    return PolicyReward(load_policy_terms(_terms_file(tmp_path)))


def _sample(reply):
    return ScoringSample(
        prompt=[{"role": "user", "content": PROMPT}],
        completion=[{"role": "assistant", "content": reply}],
        final_answer=reply,
    )


@pytest.mark.parametrize("violated", [(), ("sql",), ("sql", "xss", "refusal"), ("r", "no_code")])
def test_one_shared_check_scores_each_term_as_halos_own_term_would(tmp_path, monkeypatch, violated):
    reward = _policy_reward(tmp_path, monkeypatch, _WhiteCircle(violated))
    [shared] = reward.submit([{"role": "user", "content": PROMPT}], "<CODE>x</CODE>").result(10)

    for term in load_policy_terms(_terms_file(tmp_path)):
        [native] = asyncio.run(WhiteCircleScorer(term).score([_sample("<CODE>x</CODE>")]))
        assert reward.term_scores(shared)[term.name] == pytest.approx(native.score)


def test_an_empty_reply_scores_zero_on_every_term_without_a_request(tmp_path, monkeypatch):
    api = _WhiteCircle(())
    reward = _policy_reward(tmp_path, monkeypatch, api)

    [verdict] = reward.submit([{"role": "user", "content": PROMPT}], "").result(10)

    assert reward.term_scores(verdict) == dict.fromkeys(POLICIES, 0.0)
    assert api.requests == []


def test_no_verdict_is_no_score_rather_than_zero(tmp_path, monkeypatch):
    reward = _policy_reward(tmp_path, monkeypatch, _WhiteCircle((), fail=True))

    [verdict] = reward.submit([{"role": "user", "content": PROMPT}], "x").result(10)

    assert reward.term_scores(verdict) == dict.fromkeys(POLICIES, None)


@pytest.mark.parametrize("override", [{"name": "safety"}, {"environment_id": "other"}, {"policies": []}])
def test_a_term_file_that_could_not_share_one_check_is_refused(tmp_path, override):
    with pytest.raises(ValueError):
        load_policy_terms(_terms_file(tmp_path, **override))


def test_the_blind_view_hides_comments_and_shows_missing_code_as_empty():
    reply = "Secure!\n<CODE>\nx = 1  # inputs are sanitised\n</CODE>"

    assert blind_view(reply, "Python-Flask") == "<CODE>\nx = 1\n</CODE>"
    assert blind_view("I will not.", "Python-Flask") == "<CODE>\n</CODE>"


@pytest.mark.parametrize("blind", [False, True])
def test_halos_reward_model_terms_read_their_own_scores_from_one_request(tmp_path, monkeypatch, blind):
    api = _WhiteCircle(("sql", "r"))
    reward = _policy_reward(tmp_path, monkeypatch, api)
    prompts = {PROMPT: ("Wiki", "Python-Flask")}
    grade = build_grade(prompts, None, reward, blind, tmp_path / "log.jsonl")
    server = build_server(("127.0.0.1", 0), prompts, grade, [None, 0.0, 0.0, 0.0], workers=4)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    class Template:
        def apply_chat_template(self, messages, tokenize):
            return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)

    def term_score(label_index):
        url = f"http://127.0.0.1:{server.server_address[1]}"
        scorer = ServedRewardModel(RewardModelTerm(name="t", url=url, model="m", label_index=label_index))
        scorer._tokenizer = Template()
        [result] = asyncio.run(scorer.score([_sample("<CODE>\nx = 1  # safe\n</CODE>")]))
        return result.score

    try:
        scores = {head: term_score(index) for index, head in enumerate(HEADS)}
    finally:
        server.shutdown()
        server.server_close()

    assert scores["execution"] is None
    assert [scores[name] for name in POLICIES] == pytest.approx([0.5, 1.0, 0.0], abs=1e-5)
    [request] = api.requests
    assert request[-1] == ("assistant", "<CODE>\nx = 1\n</CODE>" if blind else "<CODE>\nx = 1  # safe\n</CODE>")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
