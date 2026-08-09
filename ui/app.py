"""Streamlit UI — every Week 5 switch, live, with the evidence next to it.

Run it::

    streamlit run ui/app.py --server.port 8501

Why this talks to the pipeline directly
---------------------------------------
The Week 3 UI posted to a FastAPI service on port 8000, which meant two
processes to start and a confusing failure mode when only one was running. This
imports the pipeline instead: one command, and the sidebar switches take effect
immediately because they are passed to each call rather than read from a server's
startup configuration. ``api/main.py`` still exposes the same functionality over
HTTP for programmatic clients — this is a second front end on one engine, not a
replacement.

Four tabs
---------
**Ask**       one question, with the answer streamed or batched, and the full
              observability record shown underneath.
**Batch run** the CSV pipeline with a live progress bar.
**Database**  what was persisted: runs, answers, and every API call including
              the rejected ones.
**Logs**      the JSON log, parsed and filterable.

Async from a sync framework
---------------------------
Streamlit's script model is synchronous, so each async call is driven by
:func:`run_async`, which owns one event loop per session. Calling
``asyncio.run`` per interaction would instead build and tear down a loop each
time, which closes the HTTP connection pool underneath the OpenAI client and
turns every question into a fresh TLS handshake.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import streamlit as st

# Make the repo root importable when Streamlit runs this file by path.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.cost import RATES  # noqa: E402
from src.pipeline.errors import BudgetExceededError, PipelineError  # noqa: E402
from src.pipeline.models import Question  # noqa: E402
from src.pipeline.pipeline import ask_llm, load_questions, run_pipeline, stream_answer  # noqa: E402
from src.pipeline.recorder import install_recorder  # noqa: E402
from src.pipeline.settings import Settings, load_settings  # noqa: E402
from src.pipeline.store import (  # noqa: E402
    connect,
    fetch_answers,
    fetch_calls,
    fetch_runs,
    usage_totals,
)
from src.pipeline.token_guard import estimate_prompt_tokens  # noqa: E402

st.set_page_config(page_title="Knowledge Assistant", page_icon="🤖", layout="wide")

LANGUAGES = [
    "Spanish", "French", "German", "Hindi", "Tamil", "Japanese",
    "Mandarin Chinese", "Arabic", "Portuguese", "Russian",
]


# ─────────────────────────────────────────────────────────────────────────────
# Async plumbing
# ─────────────────────────────────────────────────────────────────────────────
def get_loop() -> asyncio.AbstractEventLoop:
    """Return this session's event loop, creating it once.

    Kept in ``session_state`` so the OpenAI client's connection pool survives
    between interactions instead of being torn down after every question.
    """
    if "event_loop" not in st.session_state:
        st.session_state.event_loop = asyncio.new_event_loop()
    return st.session_state.event_loop


def run_async(coro):
    """Run a coroutine to completion on the session's loop."""
    return get_loop().run_until_complete(coro)


def iter_stream(agen) -> Iterator[Any]:
    """Drive an async generator from synchronous code, one item at a time.

    ``st.write_stream`` wants a plain iterator, but the pipeline yields
    asynchronously. Stepping the generator with ``__anext__`` — rather than
    collecting it into a list first — is what keeps the text appearing as it
    arrives, which is the entire point of the streaming switch.
    """
    loop = get_loop()
    iterator = agen.__aiter__()
    while True:
        try:
            yield loop.run_until_complete(iterator.__anext__())
        except StopAsyncIteration:
            return


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — the switches
# ─────────────────────────────────────────────────────────────────────────────
def sidebar_settings() -> Settings:
    """Render the switch panel and return the resulting ``Settings``.

    Rebuilt on every rerun, so a toggle applies to the very next call. Invalid
    combinations surface as a validation error here rather than as a failure
    twenty questions into a batch run.
    """
    st.sidebar.title("⚙️ Settings")
    st.sidebar.caption("Every switch below is a field on `Settings`.")

    defaults = load_settings()

    with st.sidebar.expander("Provider", expanded=True):
        use_fake = st.toggle(
            "Offline fake LLM",
            value=defaults.use_fake,
            key="use_fake",
            help="Answer from a canned table instead of the API. No key, no network, no cost.",
        )
        model = st.selectbox(
            "Model",
            sorted(RATES),
            index=sorted(RATES).index(defaults.model),
            key="model",
            help="Only priced models are selectable — cost tracking needs a rate.",
        )
        in_rate, out_rate = RATES[model]
        st.caption(f"${in_rate:.2f} / 1M input · ${out_rate:.2f} / 1M output")
        temperature = st.slider("Temperature", 0.0, 2.0, defaults.temperature, 0.1, key="temperature")
        max_completion_tokens = st.number_input(
            "Max output tokens", 50, 4000, defaults.max_completion_tokens, 50, key="max_completion_tokens"
        )

    with st.sidebar.expander("① Streaming", expanded=True):
        enable_streaming = st.toggle(
            "Enable streaming",
            value=defaults.enable_streaming,
            key="enable_streaming",
            help=(
                "Call the API with stream=True. Usage is still captured via "
                "stream_options, so observability is identical either way."
            ),
        )

    with st.sidebar.expander("② Pre-call budget guard", expanded=True):
        enable_token_guard = st.toggle(
            "Enable token/cost guard",
            value=defaults.enable_token_guard,
            key="enable_token_guard",
            help="Estimate with tiktoken before calling, and reject if a ceiling is exceeded.",
        )
        max_prompt_tokens = st.number_input(
            "Max prompt tokens", 10, 128_000, defaults.max_prompt_tokens, 100,
            key="max_prompt_tokens", disabled=not enable_token_guard,
        )
        max_estimated_cost_usd = st.number_input(
            "Max estimated cost (USD/call)", 0.0001, 5.0, defaults.max_estimated_cost_usd,
            0.001, format="%.4f", key="max_estimated_cost_usd", disabled=not enable_token_guard,
        )
        if enable_token_guard:
            floor = max_completion_tokens * out_rate / 1_000_000
            st.caption(f"Output-only floor for this model: ${floor:.6f} per call.")

    with st.sidebar.expander("③ Structured output", expanded=True):
        use_structured_output = st.toggle(
            "Enforce the answer schema",
            value=defaults.use_structured_output,
            key="use_structured_output",
            help=(
                "Force content + confidence + sources + sentiment + translation via "
                "tool-calling. Off returns plain text only."
            ),
        )
        translation_language = st.selectbox(
            "Translate into",
            LANGUAGES,
            index=LANGUAGES.index(defaults.translation_language)
            if defaults.translation_language in LANGUAGES
            else 0,
            key="translation_language",
            disabled=not use_structured_output,
        )
        require_sources = st.checkbox(
            "Require sources",
            value=defaults.require_sources,
            key="require_sources",
            disabled=not use_structured_output,
            help="Off by default: with no retrieval corpus yet, a model told to cite will invent.",
        )

    with st.sidebar.expander("Batch run"):
        batch_size = st.slider("Batch size", 1, 20, defaults.batch_size, key="batch_size")
        max_retries = st.slider("Max attempts per question", 1, 10, defaults.max_retries, key="max_retries")
        fail_rate = st.slider(
            "Injected failure rate", 0.0, 1.0, defaults.fail_rate, 0.05, key="fail_rate",
            help="Fake path only — forces retries so backoff can be demonstrated.",
        )

    try:
        return load_settings(
            use_fake=use_fake,
            model=model,
            temperature=temperature,
            max_completion_tokens=int(max_completion_tokens),
            enable_streaming=enable_streaming,
            enable_token_guard=enable_token_guard,
            max_prompt_tokens=int(max_prompt_tokens),
            max_estimated_cost_usd=float(max_estimated_cost_usd),
            use_structured_output=use_structured_output,
            translation_language=translation_language,
            require_sources=require_sources,
            batch_size=batch_size,
            max_retries=max_retries,
            fail_rate=fail_rate,
        )
    except Exception as exc:
        st.sidebar.error(f"Invalid configuration: {exc}")
        st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# Shared rendering
# ─────────────────────────────────────────────────────────────────────────────
def show_record(record) -> None:
    """Render an ``LLMCallRecord``: the observability data, then the extras."""
    st.subheader("Call record")
    a, b, c, d = st.columns(4)
    a.metric("Finish reason", record.finish_reason or "—")
    b.metric("Total tokens", f"{record.total_tokens:,}")
    c.metric("Cost", f"${record.cost_usd:.6f}")
    d.metric("Latency", f"{record.latency_ms:,.0f} ms")

    a, b, c, d = st.columns(4)
    a.metric("Prompt tokens", f"{record.prompt_tokens:,}")
    b.metric("Completion tokens", f"{record.completion_tokens:,}")
    c.metric("Estimated prompt", f"{record.estimated_prompt_tokens:,}")
    # The estimate covers the prompt only, so it is comparable to prompt_tokens
    # and nothing else — this is how the guard's accuracy gets audited.
    drift = record.estimated_prompt_tokens - record.prompt_tokens
    d.metric("Estimate drift", f"{drift:+,}", help="tiktoken estimate minus billed prompt tokens.")
    if record.is_fake:
        st.caption(
            "Estimate drift is meaningless in fake mode — the fake LLM invents its token "
            "counts, so there is no billed number to compare the estimate against."
        )

    if record.structured:
        st.subheader("Structured fields")
        left, right = st.columns([1, 2])
        with left:
            confidence = record.confidence
            if confidence is not None:
                st.metric("Confidence", f"{confidence:.0%}")
                st.progress(confidence)
            emoji = {"positive": "🙂", "neutral": "😐", "negative": "🙁"}
            st.metric("Sentiment", f"{emoji.get(record.sentiment or '', '')} {record.sentiment or '—'}")
        with right:
            if record.translation:
                st.markdown(f"**Translation — {record.translation_language}**")
                st.info(record.translation)
            if record.sources:
                st.markdown("**Sources**")
                for source in record.sources:
                    st.markdown(f"- {source}")

    with st.expander("Raw record (as logged and persisted)"):
        st.json(record.model_dump(mode="json"))


def show_error(exc: Exception) -> None:
    """Render an exception, distinguishing a guard rejection from a real failure."""
    if isinstance(exc, BudgetExceededError):
        st.warning(f"🛑 **Rejected before calling.** {exc}")
        st.caption(
            "No request was sent and nothing was billed. Raise the ceiling in the sidebar, "
            "shorten the prompt, or switch the guard off."
        )
    elif isinstance(exc, PipelineError):
        st.error(f"Pipeline error: {exc}")
    else:
        message = str(exc)
        st.error(f"{type(exc).__name__}: {message}")
        if "insufficient_quota" in message or "credit balance" in message.lower():
            st.info(
                "The API key is valid but the account has no credits. Add credits, or flip "
                "**Offline fake LLM** in the sidebar to exercise the whole app without one."
            )


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Ask
# ─────────────────────────────────────────────────────────────────────────────
def tab_ask(settings: Settings) -> None:
    """One question, answered with the current switches."""
    st.header("Ask a question")

    question = st.text_area(
        "Your question",
        value=st.session_state.get("question", "What is retrieval-augmented generation?"),
        height=100,
    )

    # A live estimate, before anything is sent — the guard's decision, previewed.
    if question.strip():
        tools = None
        if settings.use_structured_output:
            from src.pipeline.schemas import build_answer_tool

            tools = [build_answer_tool(settings.translation_language, require_sources=settings.require_sources)]
        estimate, exact = estimate_prompt_tokens(
            [{"role": "user", "content": question}], settings.model, tools
        )
        in_rate, out_rate = RATES[settings.model]
        worst = (estimate * in_rate + settings.max_completion_tokens * out_rate) / 1_000_000

        cols = st.columns(3)
        cols[0].metric("Estimated prompt tokens", f"{estimate:,}" + ("" if exact else " ~"))
        cols[1].metric("Worst-case cost", f"${worst:.6f}")
        if settings.enable_token_guard:
            blocked = estimate > settings.max_prompt_tokens or worst > settings.max_estimated_cost_usd
            cols[2].metric("Guard verdict", "🛑 would reject" if blocked else "✅ would allow")
        else:
            cols[2].metric("Guard verdict", "guard off")

    if not st.button("Ask", type="primary", disabled=not question.strip()):
        return

    st.session_state.question = question
    mode = "streaming" if settings.enable_streaming else "batched"
    st.caption(
        f"Calling **{settings.model}** ({'offline fake' if settings.use_fake else 'real API'}) — "
        f"{mode}, structured output {'on' if settings.use_structured_output else 'off'}."
    )

    try:
        if settings.enable_streaming:
            holder: dict[str, Any] = {}

            def deltas() -> Iterator[str]:
                """Yield text for ``write_stream``, keeping the final record aside."""
                for event in iter_stream(stream_answer(question, settings)):
                    if event.record is not None:
                        holder["record"] = event.record
                    if event.delta:
                        yield event.delta

            st.markdown("### Answer")
            st.write_stream(deltas())
            record = holder.get("record")
        else:
            with st.spinner("Waiting for the full response…"):
                record = run_async(ask_llm(Question(text=question), settings))
            st.markdown("### Answer")
            st.markdown(record.content)
    except Exception as exc:
        show_error(exc)
        return

    if record is not None:
        show_record(record)
        st.success("Logged to `logs/pipeline.log` and persisted to the `llm_calls` table.")


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Batch run
# ─────────────────────────────────────────────────────────────────────────────
def tab_batch(settings: Settings) -> None:
    """Run the whole CSV through the pipeline."""
    st.header("Batch run")
    st.caption(f"Source: `{settings.questions_csv}`")

    try:
        questions = load_questions(settings.questions_csv)
    except FileNotFoundError:
        st.error(f"No questions file at `{settings.questions_csv}`.")
        return

    st.write(f"**{len(questions)}** questions, in batches of **{settings.batch_size}**.")
    with st.expander("Preview"):
        st.dataframe(
            pd.DataFrame({"question": [q.text for q in questions]}),
            width="stretch",
            hide_index=True,
        )

    if not settings.use_fake:
        in_rate, out_rate = RATES[settings.model]
        rough = len(questions) * (200 * in_rate + settings.max_completion_tokens * out_rate) / 1_000_000
        st.warning(f"This calls the real API. Worst-case spend: about **${rough:.4f}**.")

    if not st.button("Run the pipeline", type="primary"):
        return

    bar = st.progress(0.0, text="Starting…")
    started = time.time()

    def on_progress(done: int, total: int) -> None:
        bar.progress(done / total, text=f"{done} / {total} questions · {time.time() - started:.1f}s")

    try:
        summary, answers, failures = run_async(run_pipeline(settings, on_progress))
    except Exception as exc:
        bar.empty()
        show_error(exc)
        return

    bar.progress(1.0, text=f"Done in {summary.elapsed_seconds:.1f}s")

    cols = st.columns(5)
    cols[0].metric("Answered", f"{summary.n_succeeded}/{summary.n_questions}")
    cols[1].metric("Rejected", summary.n_rejected, help="Refused by the pre-call guard.")
    cols[2].metric("Failed", summary.n_failed)
    cols[3].metric("Total tokens", f"{summary.total_tokens:,}")
    cols[4].metric("Cost", f"${summary.total_cost_usd:.6f}")

    if answers:
        st.subheader("Answers")
        frame = pd.DataFrame([a.model_dump(mode="json") for a in answers])
        columns = [
            c
            for c in ["question", "text", "confidence", "sentiment", "translation",
                      "finish_reason", "total_tokens", "cost_usd", "retries", "latency_ms"]
            if c in frame.columns
        ]
        st.dataframe(frame[columns], width="stretch", hide_index=True)

    if failures:
        st.subheader(f"{len(failures)} unanswered")
        st.dataframe(
            pd.DataFrame(
                [
                    {"question": q, "reason": type(e).__name__, "detail": str(e)}
                    for q, e in failures
                ]
            ),
            width="stretch",
            hide_index=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Database
# ─────────────────────────────────────────────────────────────────────────────
def tab_database(settings: Settings) -> None:
    """What was persisted — the evidence behind every metric above."""
    st.header("Database")
    st.caption(f"`{settings.results_db}` · schema v2 · runs · answers · llm_calls")

    try:
        con = connect(settings.results_db)
    except Exception as exc:
        st.error(f"Could not open the database: {exc}")
        return

    try:
        totals = usage_totals(con)
        cols = st.columns(6)
        cols[0].metric("API calls", f"{totals['n_calls']:,}")
        cols[1].metric("Prompt tokens", f"{totals['prompt_tokens']:,}")
        cols[2].metric("Completion tokens", f"{totals['completion_tokens']:,}")
        cols[3].metric("Lifetime cost", f"${totals['cost_usd']:.6f}")
        cols[4].metric("Rejected", f"{totals['n_rejected']:,}")
        cols[5].metric("Errors", f"{totals['n_errors']:,}")

        calls_tab, answers_tab, runs_tab = st.tabs(["API calls", "Answers", "Runs"])

        with calls_tab:
            st.caption("One row per API call — including calls the guard refused to make.")
            status = st.selectbox("Status", ["all", "ok", "rejected", "error"])
            rows = fetch_calls(con, limit=500, status=None if status == "all" else status)
            if rows:
                frame = pd.DataFrame(rows)
                preferred = [
                    "id", "run_id", "status", "question", "content", "finish_reason",
                    "prompt_tokens", "completion_tokens", "total_tokens",
                    "estimated_prompt_tokens", "cost_usd", "latency_ms", "confidence",
                    "sentiment", "translation", "streamed", "structured", "is_fake",
                    "model_version", "request_id", "error",
                ]
                st.dataframe(
                    frame[[c for c in preferred if c in frame.columns]],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No calls recorded yet. Ask a question or run a batch.")

        with answers_tab:
            rows = fetch_answers(con, limit=500)
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            else:
                st.info("No answers persisted yet.")

        with runs_tab:
            rows = fetch_runs(con)
            if rows:
                frame = pd.DataFrame(rows)
                frame["started"] = pd.to_datetime(frame["started_at"], unit="s")
                preferred = [
                    "id", "started", "elapsed_seconds", "n_questions", "n_succeeded",
                    "n_rejected", "n_failed", "n_retries_total", "total_tokens",
                    "total_cost_usd", "model", "streamed", "structured", "use_fake",
                ]
                st.dataframe(
                    frame[[c for c in preferred if c in frame.columns]],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No runs recorded yet.")
    finally:
        con.close()


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Logs
# ─────────────────────────────────────────────────────────────────────────────
def tab_logs(settings: Settings) -> None:
    """The JSON log, parsed — the same records, from the other persistence path."""
    st.header("Logs")
    st.caption(f"`{settings.log_path}` — one JSON object per line.")

    path = Path(settings.log_path)
    if not path.exists():
        st.info("No log file yet.")
        return

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    records = []
    for line in lines[-2000:]:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a partially written final line during an active run

    if not records:
        st.info("The log file has no parseable records yet.")
        return

    events = sorted({r.get("event", "—") for r in records})
    chosen = st.multiselect("Event types", events, default=events)
    filtered = [r for r in records if r.get("event", "—") in chosen]

    st.caption(f"{len(filtered):,} of {len(records):,} records shown (newest last).")
    frame = pd.DataFrame(filtered)
    if "ts" in frame.columns:
        frame.insert(0, "time", pd.to_datetime(frame["ts"], unit="s"))
    st.dataframe(frame.tail(300), width="stretch", hide_index=True)

    with st.expander("Most recent record, raw"):
        st.json(filtered[-1])


# ─────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    settings = sidebar_settings()

    # Install the recorder once per session so ad-hoc questions from the Ask tab
    # are persisted alongside batch calls.
    if st.session_state.get("recorder_db") != str(settings.results_db):
        install_recorder(settings.results_db)
        st.session_state.recorder_db = str(settings.results_db)

    st.title("🤖 Knowledge Assistant")
    st.caption(
        f"**{settings.model}** · {'offline fake' if settings.use_fake else 'real API'} · "
        f"streaming {'on' if settings.enable_streaming else 'off'} · "
        f"guard {'on' if settings.enable_token_guard else 'off'} · "
        f"structured {'on' if settings.use_structured_output else 'off'}"
    )

    ask, batch, database, logs = st.tabs(["💬 Ask", "📦 Batch run", "🗄️ Database", "📜 Logs"])
    with ask:
        tab_ask(settings)
    with batch:
        tab_batch(settings)
    with database:
        tab_database(settings)
    with logs:
        tab_logs(settings)


main()
