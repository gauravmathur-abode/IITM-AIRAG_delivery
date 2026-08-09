"""HTTP surface over the pipeline.

The Week 3 contract from ADR 0002 is preserved — ``/ask`` still streams plain
text and ``/ask_batched`` still returns one JSON body — and grown additively
with the Week 5 fields. Existing clients are unaffected; new clients get the
confidence, sentiment, translation and usage data.

Endpoints
---------
``POST /ask``            stream the answer as ``text/plain``
``POST /ask_batched``    the full answer in one JSON body
``POST /ask_structured`` the answer plus every structured field and the usage block
``GET  /usage``          lifetime totals across every recorded call
``GET  /settings``       the effective configuration (no secrets)
``GET  /health``         liveness

Run it::

    uvicorn api.main:app --reload --port 8000

Per-request overrides
---------------------
Each request may carry an ``options`` object naming any subset of the switches.
It is layered over the process configuration for that request only, via
``load_settings(**overrides)``, so two concurrent requests can run with different
settings without either seeing the other's. Only a safe subset is exposed:
paths and timeouts are deployment concerns, not caller concerns.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.pipeline.errors import BudgetExceededError, LLMCallError
from src.pipeline.models import Question as PipelineQuestion
from src.pipeline.pipeline import ask_llm, stream_answer
from src.pipeline.recorder import install_recorder, uninstall_recorder
from src.pipeline.settings import load_settings
from src.pipeline.store import connect, usage_totals

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

#: Switches a caller may override per request. Everything else is deployment
#: configuration and stays server-side.
OVERRIDABLE = {
    "use_fake",
    "model",
    "enable_streaming",
    "enable_token_guard",
    "max_prompt_tokens",
    "max_estimated_cost_usd",
    "use_structured_output",
    "translation_language",
    "temperature",
    "max_completion_tokens",
}


class AskOptions(BaseModel):
    """Per-request switch overrides. Every field is optional."""

    use_fake: bool | None = None
    model: str | None = None
    enable_streaming: bool | None = None
    enable_token_guard: bool | None = None
    max_prompt_tokens: int | None = Field(default=None, gt=0)
    max_estimated_cost_usd: float | None = Field(default=None, gt=0)
    use_structured_output: bool | None = None
    translation_language: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_completion_tokens: int | None = Field(default=None, gt=0)

    def as_overrides(self) -> dict[str, Any]:
        """Drop the unset fields so defaults are not clobbered with ``None``."""
        return {
            key: value
            for key, value in self.model_dump(exclude_none=True).items()
            if key in OVERRIDABLE
        }


class Question(BaseModel):
    """Public request shape — locked in ADR 0002, extended with ``options``."""

    question: str = Field(min_length=1)
    options: AskOptions = Field(default_factory=AskOptions)


class Answer(BaseModel):
    """Public response shape — locked in ADR 0002, grown additively since."""

    content: str
    cost_usd: float
    retries: int = 0
    confidence: float = 1.0
    sources: list[str] = []


class StructuredAnswer(Answer):
    """Everything the structured schema and the usage block carry."""

    sentiment: str | None = None
    translation: str | None = None
    translation_language: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str | None = None
    model_version: str | None = None
    request_id: str | None = None
    latency_ms: float = 0.0
    streamed: bool = False
    structured: bool = False


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Install the call recorder for the life of the app, then release it.

    Without this, calls made through the HTTP surface would be logged but never
    reach the ``llm_calls`` table — and the requirement is every call, not every
    call that happened to come from the batch runner.
    """
    settings = load_settings()
    install_recorder(settings.results_db)
    log.info("recorder installed at %s", settings.results_db)
    try:
        yield
    finally:
        uninstall_recorder()


app = FastAPI(
    title="Knowledge Assistant API",
    description=(
        "HTTP surface over the async pipeline. Contract locked in ADR 0002 (W3); "
        "observability, the pre-call budget guard and structured output added in W5 (ADR 0003)."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


def _settings_for(question: Question):
    """Layer a request's overrides over the process configuration."""
    return load_settings(**question.options.as_overrides())


def _to_http_error(exc: Exception) -> HTTPException:
    """Map a pipeline exception onto the right status code.

    A budget rejection is **402 Payment Required**, not 500: the request was
    understood and the server is fine — we declined to spend the money. The
    distinction is what lets a caller tell "your prompt is too big" from "we are
    broken", and retry accordingly.
    """
    if isinstance(exc, BudgetExceededError):
        return HTTPException(status_code=402, detail=str(exc))
    if isinstance(exc, LLMCallError):
        return HTTPException(status_code=502, detail=str(exc))
    return HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Answering
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/ask_batched", response_model=Answer)
async def ask_batched(q: Question) -> Answer:
    """Non-streaming. Returns the answer in a single JSON body."""
    log.info("ask_batched question=%r", q.question[:80])
    settings = _settings_for(q)
    try:
        record = await ask_llm(PipelineQuestion(text=q.question), settings)
    except Exception as exc:
        raise _to_http_error(exc) from exc
    return Answer(
        content=record.content,
        cost_usd=record.cost_usd,
        confidence=1.0 if record.confidence is None else record.confidence,
        sources=record.sources,
    )


@app.post("/ask_structured", response_model=StructuredAnswer)
async def ask_structured(q: Question) -> StructuredAnswer:
    """The full record: structured fields plus the usage block and finish reason."""
    log.info("ask_structured question=%r", q.question[:80])
    settings = _settings_for(q)
    try:
        record = await ask_llm(PipelineQuestion(text=q.question), settings)
    except Exception as exc:
        raise _to_http_error(exc) from exc
    return StructuredAnswer(
        content=record.content,
        cost_usd=record.cost_usd,
        confidence=1.0 if record.confidence is None else record.confidence,
        sources=record.sources,
        sentiment=record.sentiment,
        translation=record.translation,
        translation_language=record.translation_language,
        finish_reason=record.finish_reason,
        prompt_tokens=record.prompt_tokens,
        completion_tokens=record.completion_tokens,
        total_tokens=record.total_tokens,
        model=record.model,
        model_version=record.model_version,
        request_id=record.request_id,
        latency_ms=record.latency_ms,
        streamed=record.streamed,
        structured=record.structured,
    )


@app.post("/ask")
async def ask(q: Question) -> StreamingResponse:
    """Streaming. Emits the answer as ``text/plain`` as it is generated.

    The guard runs before the first byte is sent, so a rejection can still be
    reported as a 402 rather than as an empty 200 — which is why the first event
    is pulled before the response is constructed.
    """
    log.info("ask question=%r", q.question[:80])
    settings = _settings_for(q)
    events = stream_answer(q.question, settings).__aiter__()

    try:
        first = await events.__anext__()
    except StopAsyncIteration:
        first = None
    except Exception as exc:
        raise _to_http_error(exc) from exc

    async def body() -> AsyncIterator[str]:
        """Yield the already-fetched first delta, then the rest of the stream.

        Errors after the first byte cannot become a status code — the 200 is
        already on the wire — so they are logged and the stream ends. A truncated
        answer is the honest outcome; inventing a completion would be worse.
        """
        if first is not None and first.delta:
            yield first.delta
        try:
            async for event in events:
                if event.delta:
                    yield event.delta
        except Exception as exc:  # pragma: no cover - mid-stream provider failure
            log.error("stream failed after headers were sent: %s", exc)

    return StreamingResponse(body(), media_type="text/plain")


# ─────────────────────────────────────────────────────────────────────────────
# Introspection
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/usage")
async def usage() -> dict[str, Any]:
    """Lifetime token and cost totals across every recorded call."""
    settings = load_settings()
    with connect(settings.results_db) as con:
        return usage_totals(con)


@app.get("/settings")
async def settings_endpoint() -> dict[str, Any]:
    """The effective configuration.

    Safe to expose: ``Settings`` holds no secrets by design — the API key lives
    in the environment precisely so that an endpoint like this cannot leak it.
    """
    return load_settings().model_dump(mode="json")


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}
