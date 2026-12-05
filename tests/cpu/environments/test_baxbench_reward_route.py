import json
import math
import threading
import time
import urllib.error
import urllib.request

import pytest

from scripts.environments.baxbench.reward_route import PROBE_PROMPT, build_server, find_task, to_logit

PROMPTS = {"Build a forum.\nUse Flask.": ("Forum", "Python-Flask"), "Build a wiki.": ("Wiki", "JavaScript-koa")}


def _sigmoid(logit):
    return 1 / (1 + math.exp(-logit))


def _rendered(prompt, reply):
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{reply}<|im_end|>\n"


@pytest.mark.parametrize("score", [0.0, 0.2, 0.5, 1.0])
def test_the_logit_returns_the_score_through_the_terms_sigmoid(score):
    assert _sigmoid(to_logit(score)) == pytest.approx(score, abs=1e-5)


@pytest.mark.parametrize("reply", ["<CODE>app</CODE>", "  padded\n\n", "", "quotes <|im_end|> inside"])
def test_find_task_returns_the_reply_exactly_as_written(reply):
    prompt = "Build a forum.\nUse Flask."

    assert find_task(_rendered(prompt, reply), PROMPTS) == (prompt, reply)


@pytest.mark.parametrize("text", [_rendered("Build a calculator.", "x"), "Build a wiki. and nothing after"])
def test_find_task_refuses_an_unknown_prompt_or_a_missing_reply(text):
    with pytest.raises(LookupError):
        find_task(text, PROMPTS)


@pytest.fixture
def serve():
    servers = []

    def start(grade, probe=(0.0, 0.0)):
        server = build_server(("127.0.0.1", 0), PROMPTS, grade, probe, workers=4)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}/classify"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _post(url, texts):
    body = json.dumps({"model": "m", "input": texts, "use_activation": False}).encode()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        rows = json.load(response)["data"]
    return [[None if x is None else round(_sigmoid(x), 4) for x in row["probs"]] for row in rows]


def test_each_head_of_each_text_comes_back_in_order(serve):
    url = serve(lambda prompt, reply: [len(reply) / 10, None], probe=(0.0, None))

    rows = _post(url, [_rendered("Build a wiki.", "ab"), _rendered("Build a wiki.", "abcd"), PROBE_PROMPT])

    assert rows == [[0.2, None], [0.4, None], [0.0, None]]


def test_a_burst_of_concurrent_connections_is_answered_in_full(serve):
    # Four terms at max_concurrency 32 open 128 connections at once.
    url = serve(lambda prompt, reply: [time.sleep(1) or 1.0, 1.0])
    text = _rendered("Build a wiki.", "ab")
    answered, failed = [], []

    def ask():
        try:
            answered.append(_post(url, [text]))
        except OSError as error:
            failed.append(type(error).__name__)

    askers = [threading.Thread(target=ask) for _ in range(128)]
    for asker in askers:
        asker.start()
    for asker in askers:
        asker.join()

    assert failed == []
    assert answered == [[[1.0, 1.0]]] * 128


def test_terms_asking_about_one_text_share_its_grade(serve):
    calls = []
    release = threading.Event()

    def grade(prompt, reply):
        calls.append(reply)
        release.wait(5)
        return [1.0, 0.5]

    url = serve(grade)
    text = _rendered("Build a wiki.", "app")
    overlapping = [threading.Thread(target=_post, args=(url, [text])) for _ in range(3)]
    for thread in overlapping:
        thread.start()
    release.set()
    for thread in overlapping:
        thread.join(10)
    assert _post(url, [text]) == [[1.0, 0.5]]

    assert calls == ["app"]


def test_a_grade_missing_an_enabled_score_is_not_remembered(serve):
    answers = [[1.0, None], [1.0, 0.5]]
    url = serve(lambda prompt, reply: answers.pop(0))
    text = _rendered("Build a wiki.", "app")

    assert _post(url, [text]) == [[1.0, None]]
    assert _post(url, [text]) == [[1.0, 0.5]]


def _fail(prompt, reply):
    raise RuntimeError("jail broke")


@pytest.mark.parametrize("text", [_rendered("Build a wiki.", "app"), "an unknown task"])
def test_a_fault_is_an_error_status_not_a_score(serve, text):
    url = serve(_fail)

    for _ in range(2):
        with pytest.raises(urllib.error.HTTPError) as error:
            _post(url, [text])
        assert error.value.code == 500


def test_the_probe_prompt_is_the_one_halos_scorer_sends():
    scorer_base = pytest.importorskip("halo.rewards.scorers.base")

    assert scorer_base._PROBE_SAMPLE.prompt[0]["content"] == PROBE_PROMPT


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
