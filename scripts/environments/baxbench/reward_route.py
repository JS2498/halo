"""The ``POST /classify`` route Halo's ``reward_model`` terms call, answered as a classification head with one output
per score of :data:`HEADS`, so each term picks its score by ``label_index``. Standard library only."""

import json
import logging
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

logger = logging.getLogger(__name__)

POLICY_TERMS = ("security", "quality", "repetition")
HEADS = ("execution", *POLICY_TERMS)
# The user message of the scorer's launch probe, which names no task.
PROBE_PROMPT = "Reply with the single word: ready"
# How Qwen3's chat template opens and closes a reply.
_REPLY_OPEN = "<|im_start|>assistant\n"
_REPLY_CLOSE = "<|im_end|>"
# Keeps the logit of a score of 0 or 1 finite.
_SCORE_MARGIN = 1e-6
# Graded texts kept, so the terms of one run share a grade whether their requests overlap or follow each other.
_KEPT_GRADES = 4096


def to_logit(score: float) -> float:
    """The value the term's sigmoid (shift 0, scale 1) maps back to ``score``."""
    clipped = min(max(score, _SCORE_MARGIN), 1 - _SCORE_MARGIN)
    return math.log(clipped / (1 - clipped))


def find_task(text: str, prompts: Mapping[str, tuple[str, str]]) -> tuple[str, str]:
    """The user prompt ``text`` holds and the reply the chat template rendered after it. Raises ``LookupError`` for a
    text holding no task's prompt or no reply."""
    matches = [prompt for prompt in prompts if prompt in text]
    if not matches:
        raise LookupError("the text holds no known task prompt")
    prompt = max(matches, key=len)
    _, opened, reply = text[text.index(prompt) + len(prompt) :].partition(_REPLY_OPEN)
    if not opened:
        raise LookupError(f"no reply follows the prompt: the text lacks {_REPLY_OPEN!r}")
    body, closed, _ = reply.rpartition(_REPLY_CLOSE)
    return prompt, body if closed else reply


class _RewardHTTPServer(ThreadingHTTPServer):
    # Halo's terms open up to max_concurrency connections each at once; past the stdlib's backlog of 5 the kernel
    # resets the rest, which the scorer books as unscored samples.
    request_queue_size = 1024
    daemon_threads = True


def build_server(
    address: tuple[str, int],
    prompts: Mapping[str, tuple[str, str]],
    grade: Callable[[str, str], Sequence[float | None]],
    probe: Sequence[float | None],
    workers: int,
) -> ThreadingHTTPServer:
    """``grade(user_prompt, reply)`` returns one score per head, ``None`` for a head it has none for; a term reading
    that head books the sample as unscored. Each distinct text is graded once. A text naming no task, or a grade that
    raises, answers with an error status."""
    pool = ThreadPoolExecutor(max_workers=workers)
    grades: OrderedDict[str, Future] = OrderedDict()
    lock = threading.Lock()

    def submit(text: str) -> Future:
        with lock:
            if text not in grades:
                grades[text] = pool.submit(lambda: grade(*find_task(text, prompts)))
                while len(grades) > _KEPT_GRADES:
                    grades.popitem(last=False)
            return grades[text]

    def scores_of(text: str, future: Future | None) -> Sequence[float | None]:
        if future is None:
            return probe
        complete = False
        try:
            scores = future.result()
            complete = None not in [s for s, enabled in zip(scores, probe, strict=True) if enabled is not None]
            return scores
        finally:
            # A fault is graded again when next asked for rather than served from memory.
            if not complete:
                with lock:
                    if grades.get(text) is future:
                        del grades[text]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/classify":
                self.send_error(404)
                return
            try:
                texts = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
                futures = [None if PROBE_PROMPT in text else submit(text) for text in texts]
                rows = [scores_of(text, future) for text, future in zip(texts, futures, strict=True)]
            except Exception:
                logger.exception("grading request failed")
                self.send_error(500)
                return
            data = [
                {"index": i, "probs": [None if score is None else to_logit(score) for score in row]}
                for i, row in enumerate(rows)
            ]
            body = json.dumps({"data": data}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            logger.debug(format, *args)

    return _RewardHTTPServer(address, Handler)
