"""Tests for the orchestration layer: retry policy, batching, summarising.

Everything here runs against the fake LLM, so the suite is offline, free and
deterministic. What is under test is the coordination logic — which failures are
retried, whether one bad question can sink a run, whether the summary adds up —
not the provider integration, which ``test_llm_client.py`` covers.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from src.pipeline.errors import TokenLimitExceededError
from src.pipeline.fake_llm import FakeLLMError
from src.pipeline.models import Answer, Question
from src.pipeline.pipeline import (
    ask_llm,
    ask_llm_with_retry,
    is_terminal_error,
    load_questions,
    run_in_batches,
    summarise_run,
)
from src.pipeline.settings import load_settings


def fake_settings(**overrides):
    """Settings pinned to the offline provider."""
    base = dict(use_fake=True, max_prompt_tokens=100_000, max_estimated_cost_usd=10.0)
    base.update(overrides)
    return load_settings(**base)


# ─────────────────────────────────────────────────────────────────────────────
# Single calls
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_fake_call_populates_the_full_record():
    """The fake path fills the same fields the real one does — that is its job."""
    config = fake_settings(use_structured_output=True, translation_language="German")
    record = await ask_llm(Question(text="What is RAG?"), config)

    assert record.content
    assert record.finish_reason == "stop"
    assert record.total_tokens == record.prompt_tokens + record.completion_tokens
    assert record.confidence is not None
    assert record.sentiment in {"positive", "neutral", "negative"}
    assert record.translation_language == "German"
    assert record.is_fake is True


@pytest.mark.asyncio
async def test_structured_switch_off_leaves_the_extras_empty():
    """With the switch off we report no confidence rather than inventing one."""
    config = fake_settings(use_structured_output=False)
    record = await ask_llm(Question(text="What is RAG?"), config)

    assert record.content
    assert record.confidence is None
    assert record.sentiment is None
    assert record.translation is None


@pytest.mark.asyncio
async def test_streaming_switch_reaches_the_record():
    """`enable_streaming` selects the streaming transport even in fake mode."""
    record = await ask_llm(Question(text="What is RAG?"), fake_settings(enable_streaming=True))
    assert record.streamed is True


# ─────────────────────────────────────────────────────────────────────────────
# Retry policy
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_retries_three_times_then_gives_up():
    """A persistently failing call is attempted `max_retries` times, then raises."""
    with patch(
        "src.pipeline.pipeline.ask_llm", AsyncMock(side_effect=FakeLLMError("simulated"))
    ) as call, patch("src.pipeline.pipeline.asyncio.sleep", AsyncMock()) as sleep:
        with pytest.raises(FakeLLMError):
            await ask_llm_with_retry(Question(text="q"), fake_settings(max_retries=3))

    assert call.call_count == 3
    # Backoff doubles: 1s then 2s. The third failure raises instead of sleeping.
    assert [c.args[0] for c in sleep.await_args_list] == [1, 2]


@pytest.mark.asyncio
async def test_retry_records_the_attempt_count_on_success():
    """An answer that took two tries says so, so retries show up in the summary."""
    good = await ask_llm(Question(text="What is RAG?"), fake_settings())
    with patch(
        "src.pipeline.pipeline.ask_llm", AsyncMock(side_effect=[FakeLLMError("x"), good])
    ), patch("src.pipeline.pipeline.asyncio.sleep", AsyncMock()):
        answer = await ask_llm_with_retry(Question(text="What is RAG?"), fake_settings())

    assert answer.retries == 1


@pytest.mark.asyncio
async def test_budget_rejection_is_not_retried():
    """The guard's verdict is deterministic — retrying it only wastes time."""
    config = fake_settings(enable_token_guard=True, max_prompt_tokens=5)
    with patch("src.pipeline.pipeline.asyncio.sleep", AsyncMock()) as sleep:
        with pytest.raises(TokenLimitExceededError):
            await ask_llm_with_retry(Question(text="a long question " * 20), config)

    assert sleep.await_count == 0  # no backoff was ever waited


def rate_limit_error(body: dict) -> "Exception":
    """Build a ``RateLimitError`` the way the SDK does."""
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return openai.RateLimitError("429", response=httpx.Response(429, request=request), body=body)


def test_terminal_errors_are_classified_correctly():
    """Quota exhaustion arrives as a 429 but must not be retried like one.

    The body shape here is the one the live API actually produced — the SDK
    unwraps the response's ``error`` object, so the code sits at the top level,
    not nested. An earlier version of this test asserted the nested shape and
    passed while the classifier was silently failing against the real thing.
    """
    exhausted = rate_limit_error(
        {
            "message": "You have no credits remaining.",
            "type": "insufficient_quota",
            "param": None,
            "code": "credit_balance_exhausted",
        }
    )
    throttled = rate_limit_error(
        {"message": "Rate limit reached", "type": "requests", "code": "rate_limit_exceeded"}
    )
    nested = rate_limit_error({"error": {"code": "insufficient_quota"}})

    assert is_terminal_error(exhausted) is True    # will never succeed
    assert is_terminal_error(throttled) is False   # will succeed shortly
    assert is_terminal_error(nested) is True       # older/raw payload shape
    assert is_terminal_error(FakeLLMError("transient")) is False


@pytest.mark.asyncio
async def test_terminal_error_is_not_retried():
    """A terminal error must fail on the first attempt, with no backoff."""
    exhausted = rate_limit_error(
        {"message": "no credits", "type": "insufficient_quota", "code": "credit_balance_exhausted"}
    )
    with patch(
        "src.pipeline.pipeline.ask_llm", AsyncMock(side_effect=exhausted)
    ) as call, patch("src.pipeline.pipeline.asyncio.sleep", AsyncMock()) as sleep:
        with pytest.raises(Exception):
            await ask_llm_with_retry(Question(text="q"), fake_settings(max_retries=3))

    assert call.call_count == 1   # not 3
    assert sleep.await_count == 0  # no backoff waited


# ─────────────────────────────────────────────────────────────────────────────
# Batching
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_one_failing_question_does_not_sink_the_run():
    """Failures are collected and returned; the other answers survive."""
    questions = [Question(text=f"question {i}") for i in range(4)]
    good = await ask_llm(Question(text="What is RAG?"), fake_settings())

    with patch(
        "src.pipeline.pipeline.ask_llm",
        AsyncMock(side_effect=[good, FakeLLMError("x"), FakeLLMError("x"), FakeLLMError("x"), good, good]),
    ), patch("src.pipeline.pipeline.asyncio.sleep", AsyncMock()):
        answers, failures = await run_in_batches(questions, fake_settings(batch_size=4))

    assert len(answers) == 3
    assert len(failures) == 1
    assert isinstance(failures[0][1], FakeLLMError)


@pytest.mark.asyncio
async def test_batch_size_bounds_concurrency():
    """Questions are gathered in chunks, not all at once — the rate-limit safeguard.

    Asserted on the actual fan-out width rather than only on the final count: a
    version that fired all seven concurrently would still return seven answers,
    which is exactly the regression this needs to catch.
    """
    questions = [Question(text=f"question {i}") for i in range(7)]
    widths: list[int] = []
    real_gather = __import__("asyncio").gather

    def spy(*coros, **kwargs):
        widths.append(len(coros))
        return real_gather(*coros, **kwargs)

    with patch("src.pipeline.pipeline.asyncio.gather", spy):
        answers, failures = await run_in_batches(questions, fake_settings(batch_size=3))

    assert widths == [3, 3, 1]  # never more than batch_size in flight
    assert len(answers) == 7 and not failures


@pytest.mark.asyncio
async def test_progress_callback_reports_completion():
    """The Streamlit progress bar depends on this contract."""
    questions = [Question(text=f"question {i}") for i in range(5)]
    seen: list[tuple[int, int]] = []
    await run_in_batches(questions, fake_settings(batch_size=2), lambda d, t: seen.append((d, t)))

    assert seen == [(2, 5), (4, 5), (5, 5)]


# ─────────────────────────────────────────────────────────────────────────────
# Summarising
# ─────────────────────────────────────────────────────────────────────────────
def test_summary_separates_rejections_from_failures():
    """Refusing to spend money is not the same event as the provider breaking."""
    answers = [
        Answer(question="q1", text="a1", cost_usd=0.001, retries=1, prompt_tokens=10, completion_tokens=20, total_tokens=30),
        Answer(question="q2", text="a2", cost_usd=0.002, retries=0, prompt_tokens=5, completion_tokens=15, total_tokens=20),
    ]
    failures = [
        ("q3", TokenLimitExceededError(9000, 2000, "gpt-4o-mini")),
        ("q4", FakeLLMError("provider down")),
    ]
    summary = summarise_run(answers, failures, started_at=0.0, elapsed=1.5, settings=fake_settings())

    assert summary.n_questions == 4
    assert summary.n_succeeded == 2
    assert summary.n_rejected == 1
    assert summary.n_failed == 1
    assert summary.n_retries_total == 1
    assert summary.total_cost_usd == pytest.approx(0.003)
    assert summary.total_tokens == 50


# ─────────────────────────────────────────────────────────────────────────────
# Input
# ─────────────────────────────────────────────────────────────────────────────
def test_load_questions_skips_blank_rows(tmp_path):
    """A trailing newline in the CSV must not become an empty question."""
    csv_path = tmp_path / "questions.csv"
    csv_path.write_text("text\nWhat is RAG?\n\n   \nWhat is an embedding?\n", encoding="utf-8")

    questions = load_questions(csv_path)
    assert [q.text for q in questions] == ["What is RAG?", "What is an embedding?"]
