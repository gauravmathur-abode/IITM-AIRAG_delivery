"""Async batch pipeline — the orchestration layer.

Responsibilities, and only these: load questions, decide fake versus real, retry
what is worth retrying, run batches concurrently, summarise the run, persist it.
Request construction, response parsing and observability all live in
:mod:`src.pipeline.llm_client`; the budget decision lives in
:mod:`src.pipeline.token_guard`. This module coordinates, it does not know what
a tool call looks like.

Every function takes ``settings`` as an argument. Nothing here reads module-level
configuration, which is what allows one process — the Streamlit app — to serve
one request with streaming on and the next with it off, concurrently and without
a race.

Run it::

    python -m src.pipeline.pipeline

Reconfigure without editing code::

    KA_ENABLE_STREAMING=true KA_MODEL=gpt-4o python -m src.pipeline.pipeline
"""
from __future__ import annotations

import asyncio
import csv
import json
import time
from pathlib import Path
from typing import AsyncIterator

from .errors import BudgetExceededError
from .fake_llm import fake_complete, fake_stream
from .llm_client import StreamEvent, get_client
from .logging_config import get_logger
from .models import Answer, LLMCallRecord, Question
from .recorder import install_recorder, reset_run_id, set_run_id
from .settings import RunSummary, Settings, load_settings

log = get_logger()


# ─────────────────────────────────────────────────────────────────────────────
# Input
# ─────────────────────────────────────────────────────────────────────────────
def load_questions(path: str | Path = "data/questions.csv") -> list[Question]:
    """Read questions from a CSV with a ``text`` column, skipping blank rows."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [Question(text=row["text"]) for row in rows if (row.get("text") or "").strip()]


# ─────────────────────────────────────────────────────────────────────────────
# Single call
# ─────────────────────────────────────────────────────────────────────────────
async def ask_llm(q: Question, settings: Settings | None = None) -> LLMCallRecord:
    """Make one call and return its observability record.

    Branches on two switches and nothing else: ``use_fake`` picks the provider,
    ``enable_streaming`` picks the transport. All four combinations return the
    same record — which is exactly why the rest of the pipeline can ignore them.

    Streaming here consumes the stream to completion rather than exposing the
    deltas. A batch run has no one watching the tokens arrive; the switch is
    still worth honouring so the batch path exercises the same transport the UI
    uses. For token-by-token consumption, use :func:`stream_answer`.
    """
    settings = settings or load_settings()

    if settings.use_fake:
        if settings.enable_streaming:
            return await _drain(fake_stream(q, settings, fail_rate=settings.fail_rate))
        return await fake_complete(q, settings, fail_rate=settings.fail_rate)

    client = get_client(settings)
    if settings.enable_streaming:
        return await _drain(client.astream(q, settings))
    return await client.acomplete(q, settings)


async def _drain(events: AsyncIterator[StreamEvent]) -> LLMCallRecord:
    """Consume a stream to its end and return the terminal record.

    Raises
    ------
    RuntimeError
        If the stream ended without emitting a record. The generators always
        emit one on success, so this indicates a bug rather than a bad response —
        and failing loudly beats returning a plausible empty record.
    """
    record: LLMCallRecord | None = None
    async for event in events:
        if event.record is not None:
            record = event.record
    if record is None:
        raise RuntimeError("stream ended without producing an LLMCallRecord")
    return record


def is_terminal_error(exc: BaseException) -> bool:
    """True when retrying ``exc`` cannot possibly change the outcome.

    Backoff exists for problems that pass: a rate limit that clears, a 503, a
    dropped connection. It does nothing for problems that are a property of the
    account or the request:

    * ``AuthenticationError`` / ``PermissionDeniedError`` — a bad or unauthorised
      key is bad on attempt three too.
    * ``BadRequestError`` — a malformed request stays malformed.
    * ``RateLimitError`` **with** ``insufficient_quota`` — an exhausted credit
      balance will not refill in 4 seconds. This one matters in practice: it
      arrives as a 429, which is the textbook retryable status, so without this
      check an unfunded key turns every question into three calls and 7 seconds
      of backoff before reporting the same error it could have reported at once.
      An ordinary 429 (too many requests per minute) is still retried.

    Written defensively so a change in the OpenAI SDK's exception hierarchy
    degrades to "retry anyway" rather than crashing the classifier.
    """
    try:
        import openai
    except ImportError:  # pragma: no cover - openai is a hard dependency
        return False

    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return True
    if isinstance(exc, openai.BadRequestError):
        return True
    if isinstance(exc, openai.RateLimitError):
        return _error_code(exc) in {"insufficient_quota", "credit_balance_exhausted"}
    return False


def _error_code(exc: BaseException) -> str | None:
    """Pull the provider's error code off an SDK exception.

    Three shapes are checked because the code sits in a different place
    depending on SDK version and how the exception was constructed:

    1. ``exc.code`` — what the current SDK exposes; it unwraps the response's
       ``error`` object for you.
    2. ``exc.body["code"]`` — the same unwrapped dict.
    3. ``exc.body["error"]["code"]`` — the raw HTTP payload, still wrapped.

    Reading only one of these is how a classifier silently stops classifying
    after a dependency bump — the call still raises, it just gets retried three
    times first.
    """
    code = getattr(exc, "code", None)
    if isinstance(code, str):
        return code
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        if isinstance(body.get("code"), str):
            return body["code"]
        nested = body.get("error")
        if isinstance(nested, dict) and isinstance(nested.get("code"), str):
            return nested["code"]
    return None


async def ask_llm_with_retry(
    q: Question, settings: Settings | None = None, tries: int | None = None
) -> Answer:
    """Call with exponential backoff, and return a fully populated ``Answer``.

    Waits 1s, 2s, 4s… between attempts, so a provider having a bad second gets
    time to recover instead of being hammered.

    Budget rejections are re-raised on the first attempt without retrying. The
    guard's verdict is a deterministic function of the prompt and the settings:
    attempt two would compute the identical estimate and fail identically, so
    retrying would burn 3 seconds of backoff to reach a conclusion we already
    have.

    The final exception propagates if every attempt fails — a failed question is
    surfaced, never silently dropped.
    """
    settings = settings or load_settings()
    tries = tries or settings.max_retries

    for attempt in range(tries):
        try:
            record = await ask_llm(q, settings)
            return Answer.from_call(q.text, record, retries=attempt)
        except BudgetExceededError:
            raise  # deterministic — retrying cannot change the outcome
        except Exception as exc:
            if is_terminal_error(exc):
                log.error(
                    "call_failed_terminal",
                    extra={
                        "data": {
                            "event": "call_failed",
                            "retryable": False,
                            "question": q.text[:120],
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                        }
                    },
                )
                raise
            if attempt == tries - 1:
                log.error(
                    "call_failed_permanently",
                    extra={
                        "data": {
                            "event": "call_failed",
                            "question": q.text[:120],
                            "attempts": tries,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                        }
                    },
                )
                raise
            backoff = 2**attempt
            log.warning(
                "retrying_call",
                extra={
                    "data": {
                        "event": "retry",
                        "attempt": attempt + 1,
                        "backoff_seconds": backoff,
                        "question": q.text[:120],
                        "error": str(exc),
                    }
                },
            )
            await asyncio.sleep(backoff)
    raise RuntimeError("unreachable")  # pragma: no cover


# ─────────────────────────────────────────────────────────────────────────────
# Token-by-token streaming, for the UI and the API
# ─────────────────────────────────────────────────────────────────────────────
async def stream_answer(
    question_text: str, settings: Settings | None = None
) -> AsyncIterator[StreamEvent]:
    """Yield answer deltas as they arrive, then the final record.

    Honours ``use_fake``. Does **not** honour ``enable_streaming``: a caller
    reaching for this function has asked for deltas explicitly, and silently
    returning one lump because a settings flag was off would be a worse surprise
    than ignoring the flag. Callers who want the flag respected should branch on
    it themselves and use :func:`ask_llm` for the non-streaming case.
    """
    settings = settings or load_settings()
    source = (
        fake_stream(Question(text=question_text), settings)
        if settings.use_fake
        else get_client(settings).astream(Question(text=question_text), settings)
    )
    async for event in source:
        yield event


# ─────────────────────────────────────────────────────────────────────────────
# Batching
# ─────────────────────────────────────────────────────────────────────────────
async def run_in_batches(
    questions: list[Question],
    settings: Settings,
    progress: object | None = None,
) -> tuple[list[Answer], list[tuple[str, Exception]]]:
    """Run every question in paced batches of ``settings.batch_size``.

    Concurrency is bounded rather than unlimited: firing 500 questions into one
    ``gather`` would open 500 sockets, trip provider rate limits, and turn a
    slow run into a failed one. Batches of a handful, with a short pause between
    them, keep the run well inside those limits while still overlapping the
    network waits that make async worth using at all.

    ``return_exceptions=True`` means one bad question cannot abort the run: the
    successful answers are kept and the failures are returned alongside them for
    the caller to report.

    Parameters
    ----------
    questions:
        Questions to answer.
    settings:
        Configuration for every call in the run.
    progress:
        Optional callable taking ``(done, total)``, invoked after each batch.
        Used by the Streamlit progress bar.

    Returns
    -------
    tuple
        ``(answers, failures)`` where each failure is ``(question_text, exception)``.
    """
    answers: list[Answer] = []
    failures: list[tuple[str, Exception]] = []

    for start in range(0, len(questions), settings.batch_size):
        chunk = questions[start : start + settings.batch_size]
        log.info(
            "batch_start",
            extra={
                "data": {
                    "event": "batch",
                    "batch": start // settings.batch_size + 1,
                    "size": len(chunk),
                }
            },
        )
        results = await asyncio.gather(
            *(ask_llm_with_retry(q, settings) for q in chunk),
            return_exceptions=True,
        )
        for question, result in zip(chunk, results):
            if isinstance(result, Exception):
                failures.append((question.text, result))
            else:
                answers.append(result)

        if callable(progress):
            progress(min(start + settings.batch_size, len(questions)), len(questions))

        await asyncio.sleep(0.1)  # gentle pace between batches

    return answers, failures


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
def summarise_run(
    answers: list[Answer],
    failures: list[tuple[str, Exception]],
    *,
    started_at: float,
    elapsed: float,
    settings: Settings,
) -> RunSummary:
    """Roll answers, failures and wall-clock data into one ``RunSummary``.

    Budget rejections are counted separately from other failures. They are not
    errors — they are the guard doing its job — and merging them into a single
    failure count would hide the difference between "the provider is down" and
    "we refused to spend the money".
    """
    rejected = sum(1 for _, exc in failures if isinstance(exc, BudgetExceededError))
    return RunSummary(
        started_at=started_at,
        elapsed_seconds=elapsed,
        n_questions=len(answers) + len(failures),
        n_succeeded=len(answers),
        n_failed=len(failures) - rejected,
        n_rejected=rejected,
        n_retries_total=sum(a.retries for a in answers),
        total_cost_usd=sum(a.cost_usd for a in answers),
        total_prompt_tokens=sum(a.prompt_tokens for a in answers),
        total_completion_tokens=sum(a.completion_tokens for a in answers),
        total_tokens=sum(a.total_tokens for a in answers),
        fail_rate=settings.fail_rate,
        use_fake=settings.use_fake,
        model=settings.model,
        streamed=settings.enable_streaming,
        structured=settings.use_structured_output,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Full run — used by __main__ and by the Streamlit batch tab
# ─────────────────────────────────────────────────────────────────────────────
async def run_pipeline(
    settings: Settings, progress: object | None = None
) -> tuple[RunSummary, list[Answer], list[tuple[str, Exception]]]:
    """Load, run, summarise, write ``results.json`` and persist everything to SQLite.

    Order matters here. The recorder is installed and the ``runs`` row opened
    *before* the first call, because each ``llm_calls`` row references its run —
    and the calls are what we are about to make. The summary can only be computed
    afterwards, so the row is completed at the end by ``finalise_run``.
    """
    from .store import begin_run, connect, finalise_run, write_answers

    questions = load_questions(settings.questions_csv)
    install_recorder(settings.results_db)

    started = time.time()
    with connect(settings.results_db) as con:
        run_id = begin_run(con, settings, started)

    token = set_run_id(run_id)
    log.info(
        "run_start",
        extra={
            "data": {
                "event": "run_start",
                "run_id": run_id,
                "n_questions": len(questions),
                **settings.model_dump(mode="json"),
            }
        },
    )
    try:
        answers, failures = await run_in_batches(questions, settings, progress)
    finally:
        reset_run_id(token)
    elapsed = time.time() - started

    summary = summarise_run(answers, failures, started_at=started, elapsed=elapsed, settings=settings)
    log.info(
        "run_summary",
        extra={"data": {"event": "run_summary", "run_id": run_id, **summary.model_dump(mode="json")}},
    )

    settings.results_json.write_text(
        json.dumps(
            {
                "summary": summary.model_dump(mode="json"),
                "answers": [a.model_dump(mode="json") for a in answers],
                "failures": [{"question": q, "error": str(e)} for q, e in failures],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    with connect(settings.results_db) as con:
        finalise_run(con, run_id, summary)
        write_answers(con, run_id, answers)
    log.info(
        "run_persisted",
        extra={"data": {"event": "persisted", "run_id": run_id, "db": str(settings.results_db)}},
    )

    return summary, answers, failures


def main() -> None:
    """CLI entrypoint: run the pipeline and print a human-readable summary."""
    settings = load_settings()
    summary, answers, failures = asyncio.run(run_pipeline(settings))

    print(f"\n{'─' * 62}")
    print(f"model      : {settings.model}  ({'fake' if settings.use_fake else 'real API'})")
    print(f"switches   : streaming={settings.enable_streaming}  "
          f"guard={settings.enable_token_guard}  structured={settings.use_structured_output}")
    print(f"answered   : {summary.n_succeeded}/{summary.n_questions}")
    print(f"rejected   : {summary.n_rejected} (pre-call budget guard)")
    print(f"failed     : {summary.n_failed}")
    print(f"tokens     : {summary.total_prompt_tokens} in + "
          f"{summary.total_completion_tokens} out = {summary.total_tokens}")
    print(f"cost       : ${summary.total_cost_usd:.6f}")
    print(f"elapsed    : {summary.elapsed_seconds:.2f}s")
    print(f"written to : {settings.results_json} and {settings.results_db}")
    if failures:
        print(f"\n{len(failures)} failure(s):")
        for question, exc in failures:
            print(f"  - {question[:60]!r}: {type(exc).__name__}: {exc}")
    print(f"{'─' * 62}\n")


if __name__ == "__main__":
    main()
