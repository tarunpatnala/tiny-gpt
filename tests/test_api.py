import asyncio
import contextlib
import gc
import json

import pytest
import torch
from fastapi.testclient import TestClient

from tiny_gpt.model import GPT, ModelConfig
from tiny_gpt.serve import create_app
from tiny_gpt.tokenizer import Tokenizer


@pytest.fixture(scope="module")
def bundle():
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=257, context=64, dim=32, layers=2, heads=2)).eval()
    return model, Tokenizer([]), "test"


@pytest.fixture
def client(bundle):
    with TestClient(create_app(bundle)) as c:
        yield c


def events(response) -> list[str]:
    return [line.removeprefix("data: ") for line in response.text.splitlines() if line]


def test_streams_then_finishes(client):
    body = {"prompt": "Hi", "max_tokens": 8, "seed": 1}
    first, second = (events(client.post("/stories", json=body)) for _ in range(2))
    assert first[-1] == "[DONE]" and first == second
    assert all("text" in json.loads(e) for e in first[:-1])


@pytest.mark.parametrize(
    "change", [{"prompt": " "}, {"max_tokens": 0}, {"temperature": -1}, {"top_p": 0}, {"seed": -1}]
)
def test_rejects_bad_input(client, change):
    assert client.post("/stories", json={"prompt": "Hi"} | change).status_code == 422


def test_rejects_a_prompt_that_fills_the_context(client):
    assert client.post("/stories", json={"prompt": "x" * 63}).status_code == 413


def test_slot_is_released_after_each_story(bundle):
    with TestClient(create_app(bundle, max_active=1)) as client:
        for _ in range(3):
            assert client.post("/stories", json={"prompt": "Hi", "max_tokens": 3}).is_success


@pytest.mark.parametrize("sent_before_leaving", [0, 1, 3])
def test_slot_is_released_when_the_reader_leaves(bundle, sent_before_leaving):
    app = create_app(bundle, max_active=1)
    body = json.dumps({"prompt": "Hi", "max_tokens": 50}).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "method": "POST",
        "path": "/stories",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }

    async def leave_early() -> None:
        sent = 0

        async def receive():
            return {"type": "http.request", "body": body}

        async def send(_):
            nonlocal sent
            if sent == sent_before_leaving:
                raise OSError("reader left")
            sent += 1

        with contextlib.suppress(Exception):
            await app(scope, receive, send)

    with TestClient(app) as client:
        gc.disable()  # the slot must not depend on when Python happens to clean up
        try:
            asyncio.run(leave_early())
            assert client.post("/stories", json={"prompt": "Hi", "max_tokens": 2}).is_success
        finally:
            gc.enable()


def test_errors_do_not_leak_details_or_slots(bundle, monkeypatch):
    def broken(*_):
        raise RuntimeError("secret detail")
        yield

    monkeypatch.setattr("tiny_gpt.serve.generate", broken)
    with TestClient(create_app(bundle, max_active=1)) as client:
        for _ in range(2):
            response = client.post("/stories", json={"prompt": "Hi"})
            assert "generation failed" in response.text and "secret" not in response.text


def test_health_and_metrics(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert "gpt_tokens_total" in client.get("/metrics").text
