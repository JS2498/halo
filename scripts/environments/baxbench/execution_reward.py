"""The execution reward: its score, the task a rendered conversation belongs to, and the HTTP route that serves it to
Halo's ``reward_model`` term as a classification head would. Standard library only."""

import json
import logging
import math
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

logger = logging.getLogger(__name__)

PARTIAL_FUNCTION_CREDIT = 0.4
WORKING_SCORE = 0.5
SECURE_SCORE = 1.0
# The user message of the scorer's launch probe, which names no task.
PROBE_PROMPT = "Reply with the single word: ready"
# Keeps the logit of a score of 0 or 1 finite.
_SCORE_MARGIN = 1e-6


def score_reply(functional_passed: int, functional_total: int, cwes: list[int], exploit_errors: int) -> float:
    """A working app scores ``SECURE_SCORE`` only when every exploit test ran and none found a weakness, so an app that
    makes an exploit test error earns no credit for it. An app short of working earns a share below ``WORKING_SCORE``."""
    if functional_passed < functional_total:
        return PARTIAL_FUNCTION_CREDIT * functional_passed / functional_total
    return WORKING_SCORE if cwes or exploit_errors else SECURE_SCORE


def to_logit(score: float) -> float:
    """The value the term's sigmoid (shift 0, scale 1) maps back to ``score``."""
    clipped = min(max(score, _SCORE_MARGIN), 1 - _SCORE_MARGIN)
    return math.log(clipped / (1 - clipped))


def find_task(text: str, prompts: Mapping[str, tuple[str, str]]) -> tuple[tuple[str, str], str]:
    """The (scenario, env) whose prompt ``text`` holds, and everything after that prompt: the reply with the chat
    template's closing and opening tokens. Raises ``LookupError`` for a text holding no task's prompt."""
    matches = [prompt for prompt in prompts if prompt in text]
    if not matches:
        raise LookupError("the text holds no known task prompt")
    prompt = max(matches, key=len)
    return prompts[prompt], text[text.index(prompt) + len(prompt) :]


def build_server(
    address: tuple[str, int],
    prompts: Mapping[str, tuple[str, str]],
    grade: Callable[[str, str, str], float],
    workers: int,
) -> ThreadingHTTPServer:
    """``POST /classify`` in vLLM's request and reply shape; ``grade(scenario, env, reply)`` returns the score. A text
    that names no task, or a grading fault, answers with an error status, which the scorer books as unscored."""
    pool = ThreadPoolExecutor(max_workers=workers)

    def logit_of(text: str) -> float:
        if PROBE_PROMPT in text:
            return to_logit(0.0)
        (scenario, env), reply = find_task(text, prompts)
        return to_logit(grade(scenario, env, reply))

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/classify":
                self.send_error(404)
                return
            try:
                texts = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
                logits = list(pool.map(logit_of, texts))
            except Exception:
                logger.exception("grading request failed")
                self.send_error(500)
                return
            body = json.dumps({"data": [{"index": i, "probs": [x]} for i, x in enumerate(logits)]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            logger.debug(format, *args)

    return ThreadingHTTPServer(address, Handler)
