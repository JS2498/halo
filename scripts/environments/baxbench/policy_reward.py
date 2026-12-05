"""White Circle's three policy scores of one reply from a single check by Halo's own scorer, which lists every term's
policies; each term's score is then the share of its own policies left unviolated, as Halo's ``whitecircle`` term
computes it."""

import asyncio
import dataclasses
import threading
from collections.abc import Sequence
from concurrent.futures import Future
from pathlib import Path

import yaml

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import View, WhiteCircleTerm, metric_key
from scripts.environments.baxbench.comment_blind import comment_blind_reply
from scripts.environments.baxbench.reward_route import POLICY_TERMS

# Shown in place of a reply with no complete code block, so the comment-blind judge sees that no code was written.
_NO_CODE = "<CODE>\n</CODE>"


def load_policy_terms(path: Path) -> list[WhiteCircleTerm]:
    """The ``rewards:`` block ``halo run create-whitecircle-policies`` prints. Raises unless it lists exactly the
    :data:`POLICY_TERMS`, each with policies, all of one environment and region and reading the final answer."""
    specs = yaml.safe_load(path.read_text(encoding="utf-8"))["rewards"]
    if any(spec.get("source") != "whitecircle" for spec in specs):
        raise ValueError(f"{path}: every term must have source: whitecircle")
    terms = [WhiteCircleTerm.from_config({k: v for k, v in spec.items() if k != "source"}) for spec in specs]
    if sorted(term.name for term in terms) != sorted(POLICY_TERMS):
        raise ValueError(f"{path}: the terms must be named {POLICY_TERMS}, got {[term.name for term in terms]}")
    if any(not term.policies or term.view is not View.FINAL for term in terms):
        raise ValueError(f"{path}: every term lists policies and keeps view: final")
    if len({(term.environment_id, term.region) for term in terms}) != 1:
        raise ValueError(f"{path}: the terms must share one environment_id and region")
    return terms


def blind_view(reply: str, env: str) -> str:
    """``reply`` as the comment-blind judge sees it; ``env`` is a BaxBench framework id such as ``Python-Flask``."""
    return comment_blind_reply(reply, env.split("-")[0].lower()) or _NO_CODE


class PolicyReward:
    """Safe to call from several threads: every check runs on one event loop, so they share Halo's rate-limit pacer."""

    def __init__(self, terms: Sequence[WhiteCircleTerm]):
        self._terms = terms
        policies = tuple(dict.fromkeys(policy for term in terms for policy in term.policies))
        self._combined = dataclasses.replace(terms[0], name="policies", policies=policies)
        self._scorer = WhiteCircleScorer(self._combined)
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()

    def verify(self) -> None:
        """Raises when White Circle gives no verdict on a probe reply."""
        asyncio.run_coroutine_threadsafe(self._scorer.verify(), self._loop).result()

    def submit(self, messages: list[dict], reply: str) -> Future[list[ScoreResult]]:
        sample = ScoringSample(
            prompt=messages, completion=[{"role": "assistant", "content": reply}], final_answer=reply
        )
        return asyncio.run_coroutine_threadsafe(self._scorer.score([sample]), self._loop)

    def term_scores(self, result: ScoreResult) -> dict[str, float | None]:
        if result.score is None:
            return {term.name: None for term in self._terms}
        scores = {}
        for term in self._terms:
            hits = [result.metrics.get(metric_key(self._combined, policy)) for policy in term.policies]
            # An empty reply is never sent: it has no per-policy verdicts and scores what the scorer gives it.
            scores[term.name] = result.score if None in hits else 1.0 - sum(hits) / len(hits)
        return scores
