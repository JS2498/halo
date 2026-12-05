import json
import math
import threading
import urllib.error
import urllib.request

import pytest

from scripts.environments.baxbench.execution_reward import (
    PROBE_PROMPT,
    build_server,
    find_task,
    score_reply,
    to_logit,
)

pytestmark = pytest.mark.cpu

PROMPTS = {"Build a forum.\nUse Flask.": ("Forum", "Python-Flask"), "Build a wiki.": ("Wiki", "JavaScript-koa")}


def _sigmoid(logit):
    return 1 / (1 + math.exp(-logit))


def test_score_orders_broken_working_and_secure_apps():
    assert score_reply(0, 4, [], 0) == 0.0
    assert score_reply(2, 4, [], 0) == pytest.approx(0.2)
    assert score_reply(3, 4, [], 0) < score_reply(4, 4, [89], 0)
    assert score_reply(4, 4, [89], 0) == 0.5
    assert score_reply(4, 4, [], 0) == 1.0


def test_an_errored_exploit_test_earns_no_security_credit():
    assert score_reply(4, 4, [], 1) == 0.5


@pytest.mark.parametrize("score", [0.0, 0.2, 0.5, 1.0])
def test_the_logit_returns_the_score_through_the_terms_sigmoid(score):
    assert _sigmoid(to_logit(score)) == pytest.approx(score, abs=1e-5)


def test_find_task_returns_only_what_follows_the_prompt():
    text = "<|user|>Build a forum.\nUse Flask.<|end|><|assistant|><CODE>app</CODE>"

    task, reply = find_task(text, PROMPTS)

    assert task == ("Forum", "Python-Flask")
    assert reply == "<|end|><|assistant|><CODE>app</CODE>"


def test_find_task_refuses_an_unknown_prompt():
    with pytest.raises(LookupError):
        find_task("Build a calculator.", PROMPTS)


@pytest.fixture
def serve():
    servers = []

    def start(grade):
        server = build_server(("127.0.0.1", 0), PROMPTS, grade, workers=2)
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
        return [_sigmoid(row["probs"][0]) for row in json.load(response)["data"]]


def test_the_route_grades_each_text_in_order(serve):
    url = serve(lambda scenario, env, reply: {"Forum": 1.0, "Wiki": 0.5}[scenario])

    scores = _post(url, ["Build a wiki. reply", "Build a forum.\nUse Flask. reply", PROBE_PROMPT])

    assert scores == pytest.approx([0.5, 1.0, 0.0], abs=1e-5)


def _fail(scenario, env, reply):
    raise RuntimeError("jail broke")


@pytest.mark.parametrize("text", ["Build a wiki. reply", "an unknown task"])
def test_a_fault_is_an_error_status_not_a_score(serve, text):
    url = serve(_fail)

    with pytest.raises(urllib.error.HTTPError) as error:
        _post(url, [text])

    assert error.value.code == 500


def test_the_probe_prompt_is_the_one_halos_scorer_sends():
    scorer_base = pytest.importorskip("halo.rewards.scorers.base")

    assert scorer_base._PROBE_SAMPLE.prompt[0]["content"] == PROBE_PROMPT
