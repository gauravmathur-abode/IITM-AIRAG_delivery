"""The real OpenAI call layer — one place where requests are built and responses read.

Everything the assignment asks for about API calls lives here:

* **Observability.** Every call — streaming or not, structured or not, succeeded
  or failed — produces one :class:`~src.pipeline.models.LLMCallRecord` carrying
  the content, the finish reason and the whole usage block. The record is
  written to the JSON log immediately and handed back for persistence.
* **The pre-call guard.** :func:`~src.pipeline.token_guard.check_budget` runs
  before the request is built into a network call. A rejection raises and no
  HTTP request is made.
* **Streaming.** ``Settings.enable_streaming`` switches between one response
  object and an iterator of deltas. Usage still arrives, via
  ``stream_options={"include_usage": True}`` — streaming does not cost you
  observability.
* **Structured output.** ``Settings.use_structured_output`` attaches the tool
  schema from :mod:`src.pipeline.schemas` and forces the model to fill it, so
  ``content`` arrives alongside confidence, sentiment and a translation.

The four combinations of those last two switches are all supported, and all
four converge on the same ``LLMCallRecord``. Callers never branch on them.

Threading and reuse
-------------------
:class:`LLMClient` owns one ``AsyncOpenAI`` instance, which holds a connection
pool. Build it once per process and share it (see :func:`get_client`) — building
one per call opens a new pool each time and throws away connection reuse, which
dominates latency on short prompts.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator

from .cost import compute_cost_usd
from .errors import BudgetExceededError, LLMCallError, StructuredOutputError
from .logging_config import get_logger
from .models import LLMCallRecord, Question
from .recorder import record_call, record_rejection
from .schemas import ANSWER_TOOL_NAME, build_answer_tool, tool_choice_for
from .settings import Settings
from .token_guard import check_budget

log = get_logger()

#: Sent as the system message on every call. Kept short — it is billed as input
#: on every single request.
SYSTEM_PROMPT = (
    "You are a precise technical assistant. Answer the question directly and "
    "concisely, in clear prose. If you are unsure, say so rather than guessing."
)


@dataclass
class StreamEvent:
    """One event from :meth:`LLMClient.astream`.

    Exactly one of the two fields is set:

    ``delta``
        A fragment of answer text, to append to what has already been shown.
    ``record``
        The completed :class:`LLMCallRecord`. Emitted once, as the final event,
        after the provider's usage chunk has arrived.

    Modelling the terminal record as an event (rather than a return value) keeps
    the whole call consumable by a single ``async for``, which is what both the
    FastAPI ``StreamingResponse`` and the Streamlit writer want.
    """

    delta: str | None = None
    record: LLMCallRecord | None = None


# ─────────────────────────────────────────────────────────────────────────────
# Partial-JSON decoding, for structured + streaming
# ─────────────────────────────────────────────────────────────────────────────
_JSON_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


def extract_partial_content(buffer: str) -> str:
    """Decode as much of the ``content`` field as a partial JSON string allows.

    When streaming *and* structured output are both on, the deltas are fragments
    of the tool call's JSON arguments, not readable text — the naive approach
    shows the user ``{"content": "Retrie`` on screen, or shows nothing at all
    until the call completes and throws away the point of streaming.

    This scans the partial buffer for the ``content`` value and decodes it up to
    the last complete character, stopping cleanly at a boundary that splits an
    escape sequence across two chunks. Callers emit only the newly decoded
    suffix, so the answer appears progressively and correctly.

    Returns an empty string until the value has begun — a caller emitting the
    suffix therefore emits nothing, which is the desired behaviour.

    Examples
    --------
    >>> extract_partial_content('{"content": "Retrieval-augmented')
    'Retrieval-augmented'
    >>> extract_partial_content('{"content": "line one\\\\nline')
    'line one\\nline'
    >>> extract_partial_content('{"confidence": 0.9')
    ''
    """
    key = '"content"'
    start = buffer.find(key)
    if start == -1:
        return ""
    colon = buffer.find(":", start + len(key))
    if colon == -1:
        return ""

    i = colon + 1
    while i < len(buffer) and buffer[i] in " \t\r\n":
        i += 1
    if i >= len(buffer) or buffer[i] != '"':
        return ""  # value hasn't started yet
    i += 1

    out: list[str] = []
    while i < len(buffer):
        ch = buffer[i]
        if ch == '"':
            break  # string value complete
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        # An escape sequence — it may be split across chunk boundaries, in which
        # case we stop and pick it up when the next delta completes it.
        if i + 1 >= len(buffer):
            break
        esc = buffer[i + 1]
        if esc in _JSON_ESCAPES:
            out.append(_JSON_ESCAPES[esc])
            i += 2
        elif esc == "u":
            if i + 6 > len(buffer):
                break  # \uXXXX split across chunks
            try:
                out.append(chr(int(buffer[i + 2 : i + 6], 16)))
            except ValueError:
                break
            i += 6
        else:
            break  # malformed escape; stop rather than emit garbage
    return "".join(out)


class LLMClient:
    """Async OpenAI client wrapper that enforces the guard and records every call.

    Parameters
    ----------
    settings:
        Configuration. Read at call time, not cached, so a caller may hand a
        different ``Settings`` to each method (the Streamlit sidebar does).
    client:
        An ``AsyncOpenAI`` instance to use. Injected by tests; built lazily from
        the environment when omitted.
    """

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self._client = client

    # ── Client construction ───────────────────────────────────────────────────
    @property
    def client(self) -> Any:
        """The underlying ``AsyncOpenAI``, built on first use.

        Deferred so that importing this module — which the tests and the fake
        path both do — never requires an API key or a network stack.
        """
        if self._client is None:
            from dotenv import load_dotenv
            from openai import AsyncOpenAI

            load_dotenv()
            self._client = AsyncOpenAI(timeout=self.settings.request_timeout_s)
        return self._client

    # ── Request construction ──────────────────────────────────────────────────
    def build_messages(self, question: str) -> list[dict[str, str]]:
        """Build the ``messages`` list for a question."""
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

    def build_request(self, question: str, settings: Settings) -> dict[str, Any]:
        """Build the full request payload, guard included.

        Runs :func:`check_budget` on the exact payload that would be sent — the
        same messages and the same tool schema — so the estimate prices the real
        request rather than an approximation of it.

        A rejection is persisted before it is re-raised: the decision not to
        spend money is itself an event worth keeping, and it is what a later
        "why was this question never answered?" investigation reads.

        Raises
        ------
        BudgetExceededError
            If a ceiling is breached. No request is made.
        """
        messages = self.build_messages(question)
        tools = None
        if settings.use_structured_output:
            tools = [
                build_answer_tool(
                    settings.translation_language, require_sources=settings.require_sources
                )
            ]

        try:
            estimate = check_budget(messages, settings, tools)
        except BudgetExceededError as exc:
            record_rejection(
                question,
                settings.model,
                str(exc),
                estimated_prompt_tokens=getattr(exc, "estimated_tokens", 0),
            )
            raise

        payload: dict[str, Any] = {
            "model": settings.model,
            "messages": messages,
            "temperature": settings.temperature,
            "max_tokens": settings.max_completion_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice_for(ANSWER_TOOL_NAME)
        return {"payload": payload, "estimate": estimate}

    # ── Response reading ──────────────────────────────────────────────────────
    @staticmethod
    def _read_usage(usage: Any) -> dict[str, int]:
        """Flatten a ``CompletionUsage`` object into plain ints.

        Tolerant by design: ``usage`` is ``None`` on some error paths, and the
        ``*_details`` sub-objects only exist on newer models. Missing telemetry
        must never turn a successful answer into an exception.
        """
        if usage is None:
            return {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
            }
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        completion_details = getattr(usage, "completion_tokens_details", None)
        return {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(usage, "total_tokens", 0) or 0,
            "cached_tokens": getattr(prompt_details, "cached_tokens", 0) or 0,
            "reasoning_tokens": getattr(completion_details, "reasoning_tokens", 0) or 0,
        }

    @staticmethod
    def _parse_structured(raw_arguments: str, settings: Settings) -> dict[str, Any]:
        """Parse and normalise the tool-call arguments.

        The provider enforces the schema, but the payload can still be truncated
        mid-JSON when the completion budget runs out — so this stays defensive
        and raises a retryable :class:`StructuredOutputError` rather than letting
        a ``JSONDecodeError`` escape as an unrecognised failure.
        """
        try:
            data = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            raise StructuredOutputError(
                f"tool-call arguments were not valid JSON ({exc}); "
                f"this usually means the completion was truncated — "
                f"raise Settings.max_completion_tokens. Raw prefix: {raw_arguments[:200]!r}"
            ) from exc

        if not isinstance(data, dict):
            raise StructuredOutputError(f"expected a JSON object, got {type(data).__name__}")

        confidence = data.get("confidence")
        try:
            confidence = None if confidence is None else min(1.0, max(0.0, float(confidence)))
        except (TypeError, ValueError):
            confidence = None  # a non-numeric confidence is missing telemetry, not a failure

        sources = data.get("sources") or []
        if not isinstance(sources, list):
            sources = [str(sources)]

        return {
            "content": str(data.get("content", "")),
            "confidence": confidence,
            "sources": [str(s) for s in sources],
            "sentiment": data.get("sentiment"),
            "translation": data.get("translation"),
            "translation_language": settings.translation_language,
        }

    def _finalise(
        self,
        record: LLMCallRecord,
        settings: Settings,
        question: str,
        *,
        status: str = "ok",
        error: str | None = None,
    ) -> LLMCallRecord:
        """Price the call, log it, persist it, and warn on a bad finish reason.

        Called on **every** exit path including the failing ones, which is what
        makes the ``llm_calls`` table a complete record. A call that burned
        tokens and then produced an unusable payload still cost money, and a
        cost table that omitted it would understate the bill.
        """
        record.cost_usd = compute_cost_usd(
            record.model, record.prompt_tokens, record.completion_tokens
        )
        if record.finish_reason == "length":
            log.warning(
                "answer_truncated",
                extra={
                    "data": {
                        "event": "truncated",
                        "request_id": record.request_id,
                        "max_completion_tokens": settings.max_completion_tokens,
                    }
                },
            )
        elif record.finish_reason == "content_filter":
            log.warning(
                "content_filtered",
                extra={"data": {"event": "content_filter", "request_id": record.request_id}},
            )
        log.info("llm_call", extra={"data": {**record.log_payload(), "status": status}})
        record_call(record, question=question, status=status, error=error)
        return record

    # ── Public API: non-streaming ─────────────────────────────────────────────
    async def acomplete(self, question: Question, settings: Settings | None = None) -> LLMCallRecord:
        """Make one non-streaming call and return its full record.

        Raises
        ------
        BudgetExceededError
            The pre-call guard rejected the request; nothing was sent.
        StructuredOutputError
            Structured output was on but the payload was missing or unparseable.
        LLMCallError
            The model refused, or returned no content.
        """
        settings = settings or self.settings
        built = self.build_request(question.text, settings)
        payload, estimate = built["payload"], built["estimate"]

        started = time.perf_counter()
        response = await self.client.chat.completions.create(**payload)
        latency_ms = (time.perf_counter() - started) * 1000

        choice = response.choices[0]
        record = LLMCallRecord(
            request_id=response.id,
            model=settings.model,
            model_version=response.model,
            system_fingerprint=getattr(response, "system_fingerprint", None),
            finish_reason=choice.finish_reason,
            latency_ms=latency_ms,
            streamed=False,
            structured=settings.use_structured_output,
            estimated_prompt_tokens=estimate.prompt_tokens,
            **self._read_usage(response.usage),
        )

        try:
            refusal = getattr(choice.message, "refusal", None)
            if refusal:
                raise LLMCallError(f"model refused the request: {refusal}")

            if settings.use_structured_output:
                tool_calls = choice.message.tool_calls
                if not tool_calls:
                    raise StructuredOutputError(
                        "structured output was requested but the response contained no tool "
                        f"call (finish_reason={choice.finish_reason})"
                    )
                fields = self._parse_structured(tool_calls[0].function.arguments, settings)
                for key, value in fields.items():
                    setattr(record, key, value)
            else:
                record.content = choice.message.content or ""

            if not record.content:
                raise LLMCallError(
                    f"model returned empty content (finish_reason={record.finish_reason})"
                )
        except LLMCallError as exc:
            # The tokens were spent whether or not the payload was usable, so the
            # call is still logged and persisted — with status='error' so cost
            # reporting includes it and success rates do not.
            self._finalise(record, settings, question.text, status="error", error=str(exc))
            raise

        return self._finalise(record, settings, question.text)

    # ── Public API: streaming ─────────────────────────────────────────────────
    async def astream(
        self, question: Question, settings: Settings | None = None
    ) -> AsyncIterator[StreamEvent]:
        """Make one streaming call, yielding text deltas then the final record.

        Yields :class:`StreamEvent` values: any number carrying ``delta``, then
        exactly one carrying ``record``.

        Three details make the stream trustworthy:

        * ``stream_options={"include_usage": True}`` asks for a final chunk that
          carries the usage block. Without it a streamed call reports zero tokens
          and zero cost, and streaming would silently cost you your billing data.
        * Chunks with empty ``choices`` and chunks whose ``delta.content`` is
          ``None`` are both normal — the first chunk announces the role and the
          usage chunk carries no choices at all. Both are guarded.
        * Under structured output the deltas are JSON fragments, so text is
          recovered incrementally with :func:`extract_partial_content` and the
          complete arguments are parsed once at the end.

        Raises
        ------
        BudgetExceededError
            The pre-call guard rejected the request; nothing was sent.
        StructuredOutputError, LLMCallError
            As for :meth:`acomplete`.
        """
        settings = settings or self.settings
        built = self.build_request(question.text, settings)
        payload, estimate = built["payload"], built["estimate"]
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}

        started = time.perf_counter()
        stream = await self.client.chat.completions.create(**payload)

        record = LLMCallRecord(
            model=settings.model,
            streamed=True,
            structured=settings.use_structured_output,
            estimated_prompt_tokens=estimate.prompt_tokens,
        )
        text_parts: list[str] = []       # unstructured path: raw content deltas
        tool_buffer = ""                 # structured path: accumulated JSON arguments
        emitted = 0                      # structured path: chars already yielded

        async for chunk in stream:
            # Identity fields repeat on every chunk; the first one settles them.
            if record.request_id is None:
                record.request_id = getattr(chunk, "id", None)
                record.model_version = getattr(chunk, "model", None)
                record.system_fingerprint = getattr(chunk, "system_fingerprint", None)

            # The usage chunk arrives last and carries no choices.
            if getattr(chunk, "usage", None) is not None:
                for key, value in self._read_usage(chunk.usage).items():
                    setattr(record, key, value)

            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason:
                record.finish_reason = choice.finish_reason

            delta = choice.delta
            if delta is None:
                continue

            if settings.use_structured_output:
                for call in delta.tool_calls or []:
                    if call.function and call.function.arguments:
                        tool_buffer += call.function.arguments
                decoded = extract_partial_content(tool_buffer)
                if len(decoded) > emitted:
                    yield StreamEvent(delta=decoded[emitted:])
                    emitted = len(decoded)
            elif delta.content:
                text_parts.append(delta.content)
                yield StreamEvent(delta=delta.content)

        record.latency_ms = (time.perf_counter() - started) * 1000

        try:
            if settings.use_structured_output:
                if not tool_buffer:
                    raise StructuredOutputError(
                        "structured output was requested but the stream contained no tool "
                        f"call (finish_reason={record.finish_reason})"
                    )
                fields = self._parse_structured(tool_buffer, settings)
                for key, value in fields.items():
                    setattr(record, key, value)
            else:
                record.content = "".join(text_parts)

            if not record.content:
                raise LLMCallError(
                    f"stream produced no content (finish_reason={record.finish_reason})"
                )
        except LLMCallError as exc:
            self._finalise(record, settings, question.text, status="error", error=str(exc))
            raise

        # The partial decoder emits text as it arrives; if the final parse yielded
        # more (an escape sequence that landed on the very last chunk, say), flush
        # the remainder so the streamed text equals record.content exactly.
        if settings.use_structured_output and len(record.content) > emitted:
            yield StreamEvent(delta=record.content[emitted:])

        yield StreamEvent(record=self._finalise(record, settings, question.text))


# ─────────────────────────────────────────────────────────────────────────────
# Process-wide client
# ─────────────────────────────────────────────────────────────────────────────
_shared: LLMClient | None = None


def get_client(settings: Settings) -> LLMClient:
    """Return the process-wide :class:`LLMClient`, creating it on first call.

    The connection pool is what we are sharing; ``settings`` is refreshed on the
    existing instance so a caller that reconfigures the pipeline still gets its
    own configuration without discarding warm connections.
    """
    global _shared
    if _shared is None:
        _shared = LLMClient(settings)
    else:
        _shared.settings = settings
    return _shared


def reset_client() -> None:
    """Drop the shared client. For tests, and for switching API credentials."""
    global _shared
    _shared = None
