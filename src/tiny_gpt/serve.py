"""HTTP API that streams a story as it is written."""

import json
import logging
import os
import threading
import time
from collections.abc import Generator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import torch
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, StringConstraints

from .generate import generate, load_bundle, stream_text

log = logging.getLogger("tiny_gpt")

REQUESTS = Counter("gpt_requests_total", "Requests by outcome", ["outcome"])
TOKENS = Counter("gpt_tokens_total", "Tokens generated")
SECONDS = Histogram("gpt_generation_seconds", "Time to write one story")


class ClosingStream(StreamingResponse):
    """Closes the generator as soon as the response ends, even if the reader left early.

    Otherwise its `finally` block waits for the garbage collector and the slot stays taken.
    """

    def __init__(self, events: Generator[str]):
        super().__init__(events, media_type="text/event-stream")
        self._events = events

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._events.close()


class StoryRequest(BaseModel):
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    max_tokens: int = Field(200, ge=1, le=400)
    temperature: float = Field(0.8, ge=0, le=2)
    top_p: float = Field(0.95, gt=0, le=1)
    seed: int | None = Field(None, ge=0, lt=2**63)


def create_app(bundle=None, max_active: int | None = None) -> FastAPI:
    # Each story keeps a CPU busy, so extra requests get a quick "busy" instead of a long wait.
    slots = threading.BoundedSemaphore(max_active or int(os.environ.get("MAX_ACTIVE", "4")))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
        path = Path(os.environ.get("BUNDLE_DIR", "artifacts/bundle"))
        app.state.bundle = bundle or load_bundle(path)
        yield

    app = FastAPI(title="tiny-gpt", lifespan=lifespan)

    @app.post("/stories")
    def stories(body: StoryRequest, request: Request) -> StreamingResponse:
        """Server-sent events: one `data:` line per piece of text, then `[DONE]`."""
        model, tokenizer, version = request.app.state.bundle
        prompt = tokenizer.encode(body.prompt)
        if len(prompt) + 1 >= model.cfg.context:  # one place is for the start token
            REQUESTS.labels("too_long").inc()
            raise HTTPException(413, f"prompt must be under {model.cfg.context - 1} tokens")
        if not slots.acquire(blocking=False):
            REQUESTS.labels("busy").inc()
            raise HTTPException(503, "busy, try again shortly", headers={"Retry-After": "2"})

        def events():
            start, count, outcome = time.perf_counter(), 0, "disconnected"

            def counted():
                nonlocal count
                for token in generate(
                    model,
                    prompt,
                    tokenizer.end_id,
                    body.max_tokens,
                    body.temperature,
                    body.top_p,
                    body.seed,
                ):
                    count += 1
                    yield token

            try:
                yield ""  # see next(stream) below
                for text in stream_text(tokenizer, counted()):
                    yield f"data: {json.dumps({'text': text})}\n\n"
                outcome = "ok"
                yield "data: [DONE]\n\n"
            except Exception:
                outcome = "error"
                log.exception("generation failed")
                yield f"data: {json.dumps({'error': 'generation failed'})}\n\n"
            finally:  # also runs when the reader closes the connection
                slots.release()
                seconds = time.perf_counter() - start
                REQUESTS.labels(outcome).inc()
                TOKENS.inc(count)
                SECONDS.observe(seconds)
                log.info(
                    json.dumps(
                        {
                            "event": "story",
                            "outcome": outcome,
                            "prompt_tokens": len(prompt),
                            "tokens": count,
                            "ms": round(seconds * 1000, 1),
                            "model_version": version,
                        }
                    )
                )

        stream = events()
        next(stream)  # step inside the `try`, because closing an unstarted generator skips it
        return ClosingStream(stream)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        """Answers only after the model has loaded, because startup loads it."""
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
