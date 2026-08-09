"""Offline stand-in for the real LLM call — no key, no network, no cost.

Why this exists
---------------
Tests, demos and UI work all need a model that answers. Paying an API for that
is slow, non-deterministic and expensive, and it makes the test suite depend on
someone else's uptime. This module answers from a canned table instead.

The contract is deliberately identical to :mod:`src.pipeline.llm_client`:
:func:`fake_complete` returns the same :class:`~src.pipeline.models.LLMCallRecord`
and :func:`fake_stream` yields the same
:class:`~src.pipeline.llm_client.StreamEvent` values. Every switch behaves the
same way it does against the real API — structured output populates confidence,
sentiment and translation; the token guard runs and can reject; usage and cost
are recorded. That is what makes ``use_fake`` a safe thing to flip: the code
path under test is the code path that ships.

Two things are honestly simulated rather than real:

* **Latency**, via a random sleep — without it the async batching in
  :mod:`src.pipeline.pipeline` has nothing to overlap and its concurrency is
  invisible.
* **Failure**, via ``fail_rate`` — a reliable way to exercise retry-with-backoff
  on demand, which a real API will not give you when you want it.

The translation is a labelled placeholder, not a translation. Faking that
convincingly would mean shipping a translation table nobody would trust; a
visibly marked stub is more honest than a wrong Spanish sentence.
"""
from __future__ import annotations

import asyncio
import random
import time
from typing import AsyncIterator

from .cost import compute_cost_usd
from .errors import BudgetExceededError, PipelineError
from .llm_client import StreamEvent
from .logging_config import get_logger
from .models import LLMCallRecord, Question
from .recorder import record_call, record_rejection
from .schemas import build_answer_tool
from .settings import Settings
from .token_guard import check_budget

log = get_logger()


class FakeLLMError(PipelineError):
    """Raised by the fake path when configured to fail — a simulated transient error.

    Derives from :class:`PipelineError` but *not* from ``BudgetExceededError``,
    so the retry wrapper treats it as retryable. That is the whole point of it.
    """


_CANNED: dict[str, str] = {
    "rag": (
        "RAG combines retrieval over a document corpus with an LLM, so answers "
        "are grounded in your source material rather than the model's training data."
    ),
    "vector": (
        "Vector databases power semantic search, RAG context retrieval, and "
        "recommendation systems by storing high-dimensional embeddings of text."
    ),
    "hallucin": (
        "LLMs hallucinate when they produce confident text that isn't grounded in "
        "evidence — usually because the prompt invites speculation or training "
        "coverage is thin."
    ),
    "pydantic": (
        "Pydantic gives you typed Python classes that validate data at runtime — "
        "ideal for checking LLM outputs match the shape your code expects."
    ),
    "async": (
        "Async Python lets one program work on many I/O-bound tasks at once: while "
        "awaiting a network call, the event loop runs other tasks instead of blocking."
    ),
    "embedding": (
        "An embedding is a fixed-length vector representation of text whose "
        "geometric distance correlates with semantic similarity."
    ),
    "agent": (
        "An agent is a loop that uses an LLM to decide what to do next — often "
        "combining tools, memory, and multi-step planning."
    ),
    "chunk": (
        "Chunking splits long documents into smaller passages so each one fits in "
        "the LLM's context and retrieval can return only the relevant pieces."
    ),
    "retriev": (
        "A retriever takes a user query, finds the most relevant chunks in the "
        "vector store, and passes them to the LLM as grounding context."
    ),
    "system prompt": (
        "A system prompt sets the model's role, style, and guardrails before it "
        "sees any user message — like a job description for the conversation."
    ),
    "temperature": (
        "Temperature controls randomness in the LLM's output: lower values are "
        "more focused and repeatable, higher values are more creative."
    ),
    "fine-tun": (
        "Fine-tuning teaches a model a stable style or skill from labelled examples; "
        "prefer it over RAG when the answer depends on *how* to respond, not what is known."
    ),
    "backoff": (
        "Exponential backoff doubles the wait between retries so a flaky API has "
        "time to recover and you don't hammer it with rapid-fire requests."
    ),
    "chatbot": (
        "A chatbot replies to a prompt; an agent decides what to do next in a loop "
        "and can call tools, take multi-step actions, and revise its plan."
    ),
    "gather": (
        "asyncio.gather runs many coroutines concurrently and waits for all of them "
        "to finish, returning their results in the original order."
    ),
    ".env": (
        "A .env file holds environment variables (like API keys) for local development. "
        "Load it with python-dotenv and never commit it — keep .env in .gitignore."
    ),
    "long-context": (
        "Long-context prompting trades cost and latency for simplicity: it works for "
        "small, self-contained content but doesn't scale to large or growing corpora."
    ),
    "structured log": (
        "Structured logs emit one JSON record per event so they can be filtered, "
        "aggregated, and fed into dashboards without regex parsing."
    ),
    "streaming": (
        "Streaming returns tokens as the model generates them; batching collects items "
        "and processes them together — streaming optimises perceived latency, batching "
        "optimises throughput."
    ),
    "sync": (
        "Sync I/O blocks the whole program until the call returns; async I/O yields to "
        "the event loop so other tasks can progress while one waits."
    ),
}


def _pick(text: str) -> str:
    """Return a canned answer if a keyword matches, otherwise a generic line."""
    lower = text.lower()
    for key, answer in _CANNED.items():
        if key in lower:
            return answer
    return f"(simulated answer) A grounded, concise response to: {text}"


def _sentiment_for(text: str) -> str:
    """Assign a sentiment deterministically from the answer's wording.

    Deterministic on purpose: a fake that returned a random sentiment would make
    every test that touches structured output flaky.
    """
    lower = text.lower()
    if any(word in lower for word in ("hallucinat", "fail", "incorrect", "trap", "brittle")):
        return "negative"
    if any(word in lower for word in ("powers", "ideal", "wins", "grounded", "useful")):
        return "positive"
    return "neutral"


def _build_record(question: str, settings: Settings, *, streamed: bool) -> LLMCallRecord:
    """Assemble the record a fake call returns, honouring the settings switches."""
    text = _pick(question)
    prompt_tokens = max(1, len(question) // 4)
    completion_tokens = max(1, len(text) // 4)

    record = LLMCallRecord(
        request_id=f"fake-{int(time.time() * 1000)}",
        model=settings.model,
        model_version=f"{settings.model}-fake",
        content=text,
        finish_reason="stop",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        cost_usd=compute_cost_usd(settings.model, prompt_tokens, completion_tokens),
        streamed=streamed,
        structured=settings.use_structured_output,
        is_fake=True,
    )
    if settings.use_structured_output:
        record.confidence = 0.85
        record.sentiment = _sentiment_for(text)
        record.translation_language = settings.translation_language
        record.translation = f"[{settings.translation_language} translation of the answer above]"
    return record


def _guard(question: str, settings: Settings) -> int:
    """Run the same pre-call guard the real path runs; return the token estimate.

    The fake path is free, so there is no money to protect here — but a guard
    that only engages against the real API is a guard nobody can test. Running it
    in fake mode means the rejection behaviour is exercised by the offline suite.
    """
    messages = [{"role": "user", "content": question}]
    tools = (
        [build_answer_tool(settings.translation_language, require_sources=settings.require_sources)]
        if settings.use_structured_output
        else None
    )
    try:
        return check_budget(messages, settings, tools).prompt_tokens
    except BudgetExceededError as exc:
        record_rejection(
            question,
            settings.model,
            str(exc),
            estimated_prompt_tokens=getattr(exc, "estimated_tokens", 0),
        )
        raise


async def fake_complete(
    q: Question,
    settings: Settings,
    *,
    min_latency: float = 0.3,
    max_latency: float = 1.5,
    fail_rate: float = 0.0,
) -> LLMCallRecord:
    """Non-streaming fake call — mirrors :meth:`LLMClient.acomplete`.

    Parameters
    ----------
    q:
        The question to answer.
    settings:
        Configuration; the same switches apply as on the real path.
    min_latency, max_latency:
        Simulated network jitter, in seconds.
    fail_rate:
        Probability in ``[0.0, 1.0]`` of raising :class:`FakeLLMError`.

    Raises
    ------
    BudgetExceededError
        The guard rejected the call, exactly as it would against the real API.
    FakeLLMError
        A simulated transient failure, for exercising retry-with-backoff.
    """
    estimated = _guard(q.text, settings)

    started = time.perf_counter()
    await asyncio.sleep(random.uniform(min_latency, max_latency))
    if fail_rate > 0.0 and random.random() < fail_rate:
        raise FakeLLMError(f"simulated transient failure: {q.text[:50]}")

    record = _build_record(q.text, settings, streamed=False)
    record.latency_ms = (time.perf_counter() - started) * 1000
    record.estimated_prompt_tokens = estimated
    log.info("llm_call", extra={"data": {**record.log_payload(), "status": "ok"}})
    record_call(record, question=q.text)
    return record


async def fake_stream(
    q: Question,
    settings: Settings,
    *,
    chunk_delay: float = 0.03,
    fail_rate: float = 0.0,
) -> AsyncIterator[StreamEvent]:
    """Streaming fake call — mirrors :meth:`LLMClient.astream`.

    Yields word-sized deltas, then one final event carrying the record. The
    fragments are coarser than a real tokeniser's, which is fine: what a caller
    needs to handle is *arbitrary* fragmentation, and word-sized pieces exercise
    that just as well.
    """
    estimated = _guard(q.text, settings)

    started = time.perf_counter()
    if fail_rate > 0.0 and random.random() < fail_rate:
        raise FakeLLMError(f"simulated transient failure: {q.text[:50]}")

    record = _build_record(q.text, settings, streamed=True)
    record.estimated_prompt_tokens = estimated

    # Re-attach the separator to all but the first word so the concatenated
    # deltas equal record.content exactly — a caller that compares the two
    # should find them identical, as it would on the real path.
    for index, word in enumerate(record.content.split(" ")):
        yield StreamEvent(delta=word if index == 0 else " " + word)
        await asyncio.sleep(chunk_delay)

    record.latency_ms = (time.perf_counter() - started) * 1000
    log.info("llm_call", extra={"data": {**record.log_payload(), "status": "ok"}})
    record_call(record, question=q.text)
    yield StreamEvent(record=record)
