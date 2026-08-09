"""Canonical Pydantic models for the pipeline — the single source of truth.

Before Week 5 the ``Question``/``Answer`` pair was declared twice: once in
:mod:`src.pipeline.fake_llm` and again inside :mod:`src.pipeline.pipeline`.
The two copies drifted (the real branch never grew the observability fields),
and ``store.py`` importing ``Answer`` from ``pipeline.py`` created an import
cycle that had to be broken with a deferred import at the bottom of a function.

Everything now imports from this module, which depends on nothing else in the
package. The cycle is gone and fake and real answers are guaranteed to share
one shape.

Model overview
--------------
``Question``      one unit of work going in.
``LLMCallRecord`` full observability record for a single OpenAI API call —
                  content, finish_reason and the whole usage block. Persisted
                  to the ``llm_calls`` table and emitted as one JSON log line.
``Answer``        the pipeline's result for a question, carrying the fields the
                  application cares about plus a flattened copy of the call's
                  observability data.
"""
from __future__ import annotations

import time

from pydantic import BaseModel, Field


class Question(BaseModel):
    """One question to send to the model."""

    text: str = Field(min_length=1, description="The user's question, verbatim.")


class TokenEstimate(BaseModel):
    """Pre-call estimate produced by the token guard.

    Recorded even when the call is allowed, so the log shows the estimate
    alongside the provider's real ``usage`` numbers and the accuracy of the
    local tiktoken count can be audited after the fact.
    """

    prompt_tokens: int = Field(ge=0, description="tiktoken estimate of the prompt.")
    max_completion_tokens: int = Field(
        ge=0, description="Completion budget assumed for the worst-case cost."
    )
    estimated_cost_usd: float = Field(
        ge=0.0, description="Worst-case cost: estimated prompt + full completion budget."
    )
    exact: bool = Field(
        default=True,
        description="False when tiktoken was unavailable and a chars/4 heuristic was used.",
    )


class LLMCallRecord(BaseModel):
    """Everything worth knowing about one OpenAI API call.

    This is the record the assignment asks for: **usage, finish reason and
    content** for every call we make, written to the JSON log *and* persisted
    to SQLite.

    ``request_id`` is the provider's completion id (``chatcmpl-…``) — the value
    to quote in a support ticket. ``model_version`` is the dated snapshot that
    actually served the request (e.g. ``gpt-4o-mini-2024-07-18``), which is what
    makes a result reproducible; the ``model`` field is what we *asked* for.
    """

    # ── Identity ───────────────────────────────────────────────────────────────
    request_id: str | None = Field(default=None, description="Provider completion id.")
    model: str = Field(description="Model requested by us.")
    model_version: str | None = Field(
        default=None, description="Dated model snapshot that served the request."
    )
    system_fingerprint: str | None = Field(
        default=None, description="Backend config version; changes can affect determinism."
    )

    # ── The three fields the assignment mandates ──────────────────────────────
    content: str = Field(default="", description="Answer text extracted from the response.")
    finish_reason: str | None = Field(
        default=None,
        description="Why generation stopped: stop | length | tool_calls | content_filter.",
    )
    prompt_tokens: int = Field(default=0, ge=0, description="usage.prompt_tokens.")
    completion_tokens: int = Field(default=0, ge=0, description="usage.completion_tokens.")
    total_tokens: int = Field(default=0, ge=0, description="usage.total_tokens.")
    cached_tokens: int = Field(
        default=0, ge=0, description="usage.prompt_tokens_details.cached_tokens, when present."
    )
    reasoning_tokens: int = Field(
        default=0,
        ge=0,
        description="usage.completion_tokens_details.reasoning_tokens, when present.",
    )

    # ── Derived / contextual ──────────────────────────────────────────────────
    cost_usd: float = Field(default=0.0, ge=0.0, description="Billed cost from real usage.")
    latency_ms: float = Field(default=0.0, ge=0.0, description="Wall-clock duration of the call.")
    streamed: bool = Field(default=False, description="True when stream=True was used.")
    structured: bool = Field(
        default=False, description="True when the structured-output schema was enforced."
    )
    is_fake: bool = Field(default=False, description="True for offline fake-LLM calls.")
    ts: float = Field(default_factory=time.time, description="Unix time the call completed.")

    # ── Structured-output extras (present only when `structured` is True) ─────
    confidence: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Model's self-reported confidence."
    )
    sentiment: str | None = Field(default=None, description="positive | neutral | negative.")
    translation: str | None = Field(default=None, description="Translated copy of `content`.")
    translation_language: str | None = Field(
        default=None, description="Language `translation` is written in."
    )
    sources: list[str] = Field(default_factory=list, description="Citations, when offered.")

    # ── Guard telemetry ───────────────────────────────────────────────────────
    estimated_prompt_tokens: int = Field(
        default=0, ge=0, description="Pre-call tiktoken estimate, for accuracy auditing."
    )

    def log_payload(self) -> dict:
        """Flatten to a dict for ``log.info(..., extra={"data": ...})``.

        ``content`` is truncated to 500 characters: the log is an operational
        record, not a second copy of the corpus. The full text is persisted to
        SQLite, which is the right place to read it back from.
        """
        payload = self.model_dump(mode="json")
        payload["event"] = "llm_call"
        payload["content"] = self.content[:500]
        payload["content_chars"] = len(self.content)
        if self.translation:
            payload["translation"] = self.translation[:200]
        return payload


class Answer(BaseModel):
    """The pipeline's answer to one question.

    Carries the application-level fields (``text``, ``confidence``, ``sources``)
    plus a flattened copy of the observability data from the underlying call, so
    a single ``Answer`` is self-contained for persistence and for the UI.
    """

    question: str
    text: str
    cost_usd: float = Field(default=0.0, ge=0.0)
    retries: int = Field(default=0, ge=0)

    # ── Structured-output fields ──────────────────────────────────────────────
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    sources: list[str] = Field(default_factory=list)
    sentiment: str | None = None
    translation: str | None = None
    translation_language: str | None = None

    # ── Observability, flattened from LLMCallRecord ───────────────────────────
    finish_reason: str | None = None
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    model: str | None = None
    model_version: str | None = None
    request_id: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    streamed: bool = False
    structured: bool = False

    @classmethod
    def from_call(cls, question: str, record: LLMCallRecord, *, retries: int = 0) -> "Answer":
        """Build an ``Answer`` from a completed :class:`LLMCallRecord`.

        Keeping this conversion in one place means the streaming path, the
        non-streaming path and the fake path cannot populate ``Answer``
        inconsistently.
        """
        return cls(
            question=question,
            text=record.content,
            cost_usd=record.cost_usd,
            retries=retries,
            # `confidence` defaults to 1.0 in unstructured mode: we have no
            # signal from the model, so we do not pretend to have one.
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
