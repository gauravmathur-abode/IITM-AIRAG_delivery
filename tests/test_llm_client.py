"""Tests for the real-API path: request construction, response parsing, observability.

These exercise :mod:`src.pipeline.llm_client` against the SDK-shaped fakes in
``tests/fakes.py`` rather than the live API — no key, no network, no cost, and
deterministic. What they verify is everything between "we decided to call" and
"we have a record": the payload we send, the usage and finish reason we read
back, and the structured fields we extract.

The four switch combinations (streaming × structured) are each covered, because
they are four genuinely different parsing paths that must converge on one
identical record shape.
"""
from __future__ import annotations

import json

import pytest

from src.pipeline.errors import (
    CostLimitExceededError,
    LLMCallError,
    StructuredOutputError,
    TokenLimitExceededError,
)
from src.pipeline.llm_client import LLMClient, extract_partial_content
from src.pipeline.models import Question
from src.pipeline.schemas import ANSWER_TOOL_NAME
from src.pipeline.settings import load_settings
from tests.fakes import FakeAsyncOpenAI, chat_completion, text_stream, tool_stream

STRUCTURED_PAYLOAD = {
    "content": "RAG grounds an LLM's answers in retrieved documents.",
    "confidence": 0.92,
    "sources": ["docs/rag.md"],
    "sentiment": "neutral",
    "translation": "RAG fundamenta las respuestas de un LLM en documentos recuperados.",
}


def settings(**overrides):
    """Settings for a real-path test: fake provider off, guard ceilings roomy."""
    base = dict(
        use_fake=False,
        max_prompt_tokens=100_000,
        max_estimated_cost_usd=10.0,
        translation_language="Spanish",
    )
    base.update(overrides)
    return load_settings(**base)


async def drain(events):
    """Consume a stream, returning ``(concatenated_text, final_record)``."""
    text, record = "", None
    async for event in events:
        if event.delta:
            text += event.delta
        if event.record:
            record = event.record
    return text, record


# ─────────────────────────────────────────────────────────────────────────────
# Non-streaming
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_plain_call_captures_content_finish_reason_and_usage():
    """The three mandated fields are read off a plain-text response."""
    api = FakeAsyncOpenAI(
        response=chat_completion(content="Hello.", prompt_tokens=11, completion_tokens=7)
    )
    config = settings(use_structured_output=False)
    record = await LLMClient(config, api).acomplete(Question(text="Say hi."), config)

    assert record.content == "Hello."
    assert record.finish_reason == "stop"
    assert (record.prompt_tokens, record.completion_tokens, record.total_tokens) == (11, 7, 18)
    assert record.request_id == "chatcmpl-test123"
    assert record.model_version == "gpt-4o-mini-2024-07-18"  # dated snapshot, not what we asked for
    assert record.cost_usd > 0
    assert record.latency_ms > 0
    assert record.streamed is False and record.structured is False


@pytest.mark.asyncio
async def test_structured_call_extracts_every_schema_field():
    """Confidence, sentiment and translation all survive the round trip."""
    api = FakeAsyncOpenAI(
        response=chat_completion(
            tool_arguments=json.dumps(STRUCTURED_PAYLOAD), finish_reason="tool_calls"
        )
    )
    config = settings(use_structured_output=True)
    record = await LLMClient(config, api).acomplete(Question(text="What is RAG?"), config)

    assert record.content == STRUCTURED_PAYLOAD["content"]
    assert record.confidence == 0.92
    assert record.sentiment == "neutral"
    assert record.translation == STRUCTURED_PAYLOAD["translation"]
    assert record.translation_language == "Spanish"
    assert record.sources == ["docs/rag.md"]
    assert record.structured is True


@pytest.mark.asyncio
async def test_structured_request_attaches_schema_and_forces_the_tool():
    """The schema is sent, the tool is forced, and the language reaches the model."""
    api = FakeAsyncOpenAI(response=chat_completion(tool_arguments=json.dumps(STRUCTURED_PAYLOAD)))
    config = settings(use_structured_output=True, translation_language="French")
    await LLMClient(config, api).acomplete(Question(text="What is RAG?"), config)

    sent = api.calls[0]
    assert sent["tool_choice"]["function"]["name"] == ANSWER_TOOL_NAME
    schema = sent["tools"][0]["function"]["parameters"]["properties"]
    assert set(schema) == {"content", "confidence", "sources", "sentiment", "translation"}
    assert schema["sentiment"]["enum"] == ["positive", "neutral", "negative"]
    # The target language only reaches the model through the field description.
    assert "French" in schema["translation"]["description"]
    assert sent["max_tokens"] == config.max_completion_tokens


@pytest.mark.asyncio
async def test_plain_request_sends_no_tools():
    """Switching structured output off removes the schema — and its token cost."""
    api = FakeAsyncOpenAI(response=chat_completion(content="Hi."))
    config = settings(use_structured_output=False)
    await LLMClient(config, api).acomplete(Question(text="Say hi."), config)

    assert "tools" not in api.calls[0]
    assert "tool_choice" not in api.calls[0]


# ─────────────────────────────────────────────────────────────────────────────
# Streaming
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_streaming_requests_usage_and_still_records_it():
    """Streaming must not cost us the usage block — that is what stream_options buys."""
    api = FakeAsyncOpenAI(stream_chunks=text_stream(["Hello", " there", "!"]))
    config = settings(use_structured_output=False, enable_streaming=True)
    text, record = await drain(LLMClient(config, api).astream(Question(text="Say hi."), config))

    assert api.calls[0]["stream"] is True
    assert api.calls[0]["stream_options"] == {"include_usage": True}
    assert text == "Hello there!"
    assert record.content == "Hello there!"
    assert record.finish_reason == "stop"
    assert record.total_tokens == 50  # from the usage chunk, not guessed
    assert record.cost_usd > 0
    assert record.streamed is True


@pytest.mark.asyncio
async def test_streaming_survives_role_only_and_empty_choice_chunks():
    """The guards hold against the awkward chunks a real stream actually emits."""
    api = FakeAsyncOpenAI(stream_chunks=text_stream(["a", "b"]))
    config = settings(use_structured_output=False, enable_streaming=True)
    text, record = await drain(LLMClient(config, api).astream(Question(text="q"), config))
    assert text == "ab" and record.content == "ab"


@pytest.mark.asyncio
async def test_streaming_structured_yields_readable_text_not_json():
    """Under structured + streaming the user sees prose, not JSON fragments.

    The deltas are pieces of the tool call's arguments. Emitting them raw would
    put ``{"content": "RAG gr`` on screen; the partial decoder is what turns them
    back into readable text as they arrive.
    """
    raw = json.dumps(STRUCTURED_PAYLOAD)
    # Fragment the JSON at arbitrary points, as the API does.
    pieces = [raw[i : i + 7] for i in range(0, len(raw), 7)]
    api = FakeAsyncOpenAI(stream_chunks=tool_stream(pieces))
    config = settings(use_structured_output=True, enable_streaming=True)
    text, record = await drain(LLMClient(config, api).astream(Question(text="What is RAG?"), config))

    assert "{" not in text and '"confidence"' not in text
    assert text == STRUCTURED_PAYLOAD["content"]      # progressive text == final content
    assert record.content == STRUCTURED_PAYLOAD["content"]
    assert record.confidence == 0.92
    assert record.sentiment == "neutral"
    assert record.translation == STRUCTURED_PAYLOAD["translation"]
    assert record.finish_reason == "tool_calls"
    assert record.streamed is True and record.structured is True


@pytest.mark.asyncio
async def test_streaming_and_non_streaming_produce_the_same_answer():
    """The streaming switch changes transport, not results — the core claim."""
    raw = json.dumps(STRUCTURED_PAYLOAD)
    config = settings(use_structured_output=True)

    batched = await LLMClient(config, FakeAsyncOpenAI(response=chat_completion(tool_arguments=raw))).acomplete(
        Question(text="What is RAG?"), config
    )
    _, streamed = await drain(
        LLMClient(config, FakeAsyncOpenAI(stream_chunks=tool_stream([raw[i : i + 9] for i in range(0, len(raw), 9)]))).astream(
            Question(text="What is RAG?"), config
        )
    )

    for field in ("content", "confidence", "sentiment", "translation", "sources"):
        assert getattr(batched, field) == getattr(streamed, field), field


# ─────────────────────────────────────────────────────────────────────────────
# The token / cost guard
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_token_guard_rejects_before_any_request_is_sent():
    """A rejection must cost nothing — no HTTP request at all."""
    api = FakeAsyncOpenAI(response=chat_completion(content="never reached"))
    config = settings(use_structured_output=False, enable_token_guard=True, max_prompt_tokens=5)

    with pytest.raises(TokenLimitExceededError) as excinfo:
        await LLMClient(config, api).acomplete(Question(text="a much longer question " * 20), config)

    assert api.calls == []  # the point: nothing was sent
    assert excinfo.value.limit == 5
    assert excinfo.value.estimated_tokens > 5


@pytest.mark.asyncio
async def test_cost_guard_rejects_before_any_request_is_sent():
    """The second ceiling: an affordable-looking prompt on an expensive model."""
    api = FakeAsyncOpenAI(response=chat_completion(content="never reached"))
    config = settings(
        use_structured_output=False,
        enable_token_guard=True,
        max_prompt_tokens=1_000_000,
        max_completion_tokens=1000,
        max_estimated_cost_usd=0.0007,  # just above the output-only floor of $0.0006
    )

    with pytest.raises(CostLimitExceededError):
        await LLMClient(config, api).acomplete(Question(text="word " * 4000), config)
    assert api.calls == []


@pytest.mark.asyncio
async def test_guard_switch_off_allows_an_oversized_prompt():
    """The switch genuinely disables enforcement rather than just raising the limit."""
    api = FakeAsyncOpenAI(response=chat_completion(content="Answered."))
    config = settings(use_structured_output=False, enable_token_guard=False, max_prompt_tokens=5)

    record = await LLMClient(config, api).acomplete(Question(text="long " * 100), config)

    assert record.content == "Answered."
    assert len(api.calls) == 1
    # The estimate is still recorded when unenforced, so logs stay comparable.
    assert record.estimated_prompt_tokens > 5


@pytest.mark.asyncio
async def test_guard_counts_the_tool_schema_as_input():
    """The schema is billed as input; an estimate that ignored it would undershoot."""
    api = FakeAsyncOpenAI(response=chat_completion(tool_arguments=json.dumps(STRUCTURED_PAYLOAD)))
    question = Question(text="What is RAG?")

    plain = settings(use_structured_output=False)
    structured = settings(use_structured_output=True)

    with_schema = LLMClient(structured, api).build_request(question.text, structured)["estimate"]
    without_schema = LLMClient(plain, api).build_request(question.text, plain)["estimate"]

    assert with_schema.prompt_tokens > without_schema.prompt_tokens


# ─────────────────────────────────────────────────────────────────────────────
# Failure handling
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_truncated_structured_payload_raises_a_clear_error():
    """A 'length' finish mid-JSON must not surface as a raw JSONDecodeError."""
    api = FakeAsyncOpenAI(
        response=chat_completion(tool_arguments='{"content": "half a sen', finish_reason="length")
    )
    config = settings(use_structured_output=True)

    with pytest.raises(StructuredOutputError, match="truncated"):
        await LLMClient(config, api).acomplete(Question(text="Explain everything."), config)


@pytest.mark.asyncio
async def test_missing_tool_call_raises_structured_output_error():
    """Structured output requested, prose returned — a failure, not a silent fallback."""
    api = FakeAsyncOpenAI(response=chat_completion(content="I'd rather just chat."))
    config = settings(use_structured_output=True)

    with pytest.raises(StructuredOutputError, match="no tool call"):
        await LLMClient(config, api).acomplete(Question(text="What is RAG?"), config)


@pytest.mark.asyncio
async def test_refusal_is_surfaced_as_an_error():
    """A populated `refusal` field means there is no answer to return."""
    api = FakeAsyncOpenAI(response=chat_completion(content=None, refusal="I can't help with that."))
    config = settings(use_structured_output=False)

    with pytest.raises(LLMCallError, match="refused"):
        await LLMClient(config, api).acomplete(Question(text="something"), config)


@pytest.mark.asyncio
async def test_missing_usage_block_does_not_break_the_call():
    """Absent telemetry degrades the record; it must not lose the answer."""
    response = chat_completion(content="Fine.")
    response.usage = None
    api = FakeAsyncOpenAI(response=response)
    config = settings(use_structured_output=False)

    record = await LLMClient(config, api).acomplete(Question(text="q"), config)
    assert record.content == "Fine."
    assert record.total_tokens == 0


# ─────────────────────────────────────────────────────────────────────────────
# The partial-JSON decoder, in isolation
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "buffer, expected",
    [
        ('{"content": "Retrieval', "Retrieval"),
        ('{"content": "done", "confidence": 0.9}', "done"),
        ('{"confidence": 0.9, "content": "after', "after"),
        ('{"content": "line\\nbreak', "line\nbreak"),
        ('{"content": "quote\\"inside', 'quote"inside'),
        ('{"content": "caf\\u00e9', "café"),
        ('{"content": "', ""),          # value started, nothing in it yet
        ('{"content"', ""),             # key seen, no value
        ("{", ""),                      # nothing useful yet
        ('{"content": "trailing\\', "trailing"),   # escape split across chunks
        ('{"content": "unicode\\u00', "unicode"),  # \\uXXXX split across chunks
    ],
)
def test_partial_content_decoder(buffer, expected):
    """Every awkward boundary a chunked JSON string can land on."""
    assert extract_partial_content(buffer) == expected
