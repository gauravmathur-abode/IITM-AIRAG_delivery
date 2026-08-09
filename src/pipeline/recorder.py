"""Call recorder — the bridge from "a call happened" to "a row exists".

The assignment requires that **every** OpenAI call's usage, finish reason and
content be persisted. Calls originate in three places (the batch pipeline, the
FastAPI endpoints, and ad-hoc questions from the Streamlit UI), so making each
caller remember to write a row would guarantee that one of them eventually
forgets.

Instead the call sites — :mod:`src.pipeline.llm_client` and
:mod:`src.pipeline.fake_llm` — announce each call to this module, and this
module writes it. Persistence becomes a property of making a call rather than a
step a caller has to perform.

Design notes
------------
**Opt-in, and inert until installed.** With no recorder installed every function
here is a cheap no-op, so importing the client in a unit test does not create a
database file as a side effect.

**Failures here never fail a call.** Every write is wrapped: a full disk or a
locked database degrades observability, and losing an answer the user already
paid for because we could not log it would be a worse trade.

**The run id is ambient.** ``run_id`` travels in a :class:`~contextvars.ContextVar`
rather than being threaded through every function signature. ContextVars are
copied into each task at creation, so the concurrent questions inside one
``asyncio.gather`` all see their own run's id with no plumbing and no shared
mutable state.
"""
from __future__ import annotations

import contextvars
import sqlite3
import threading
from pathlib import Path
from typing import Any

from .logging_config import get_logger
from .models import LLMCallRecord

log = get_logger()

#: The run a call belongs to. ``None`` for ad-hoc calls (the UI's single-question
#: tab), which are recorded with a NULL ``run_id``.
_current_run_id: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "current_run_id", default=None
)


class CallRecorder:
    """Persists :class:`LLMCallRecord` values to a SQLite database.

    Holds one connection guarded by a lock. ``check_same_thread=False`` is
    required because Streamlit serves each session on its own thread while the
    recorder is process-wide; the lock is what makes that safe, and it is
    uncontended in practice since writes are microseconds against calls that take
    hundreds of milliseconds.
    """

    def __init__(self, db_path: str | Path) -> None:
        from .store import connect  # deferred: store imports models, not this module

        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        # Establish/migrate the schema on the default connection, then reopen
        # with cross-thread access enabled.
        connect(self.db_path).close()
        self._con = sqlite3.connect(self.db_path, check_same_thread=False)
        self._con.execute("PRAGMA foreign_keys = ON")

    def record(
        self,
        record: LLMCallRecord,
        *,
        question: str | None = None,
        run_id: int | None = None,
        status: str = "ok",
        error: str | None = None,
    ) -> None:
        """Write one call row. Never raises."""
        from .store import write_call

        try:
            with self._lock:
                write_call(
                    self._con,
                    record,
                    question=question,
                    run_id=run_id,
                    status=status,
                    error=error,
                )
        except Exception as exc:  # pragma: no cover - defensive
            log.warning(
                "call_record_failed",
                extra={"data": {"event": "record_failed", "error": str(exc)}},
            )

    def close(self) -> None:
        """Close the connection. Safe to call more than once."""
        try:
            with self._lock:
                self._con.close()
        except Exception:  # pragma: no cover - defensive
            pass


# ─────────────────────────────────────────────────────────────────────────────
# Module-level sink
# ─────────────────────────────────────────────────────────────────────────────
_recorder: CallRecorder | None = None


def install_recorder(db_path: str | Path) -> CallRecorder:
    """Install the process-wide recorder, replacing any existing one."""
    global _recorder
    if _recorder is not None:
        _recorder.close()
    _recorder = CallRecorder(db_path)
    log.info("recorder_installed", extra={"data": {"event": "recorder", "db": str(db_path)}})
    return _recorder


def uninstall_recorder() -> None:
    """Remove the recorder and close its connection. Subsequent calls are no-ops."""
    global _recorder
    if _recorder is not None:
        _recorder.close()
    _recorder = None


def get_recorder() -> CallRecorder | None:
    """Return the installed recorder, or ``None``."""
    return _recorder


def set_run_id(run_id: int | None) -> Any:
    """Set the ambient run id for the current context.

    Returns the token from :meth:`ContextVar.set`, which the caller may pass to
    :func:`reset_run_id` to restore the previous value.
    """
    return _current_run_id.set(run_id)


def reset_run_id(token: Any) -> None:
    """Restore the run id that was in effect before :func:`set_run_id`."""
    _current_run_id.reset(token)


def current_run_id() -> int | None:
    """The run id in effect for this context, or ``None`` for ad-hoc calls."""
    return _current_run_id.get()


def record_call(
    record: LLMCallRecord,
    *,
    question: str | None = None,
    status: str = "ok",
    error: str | None = None,
) -> None:
    """Persist one call, attributing it to the ambient run. No-op when uninstalled."""
    if _recorder is None:
        return
    _recorder.record(
        record,
        question=question,
        run_id=current_run_id(),
        status=status,
        error=error,
    )


def record_rejection(
    question: str, model: str, error: str, *, estimated_prompt_tokens: int = 0
) -> None:
    """Persist a call the pre-call guard refused to make. No-op when uninstalled.

    Recorded with zeroed usage and ``status='rejected'`` — no tokens were billed
    because no request was sent, which is the whole point of the guard.
    """
    if _recorder is None:
        return
    record = LLMCallRecord(
        model=model,
        content="",
        estimated_prompt_tokens=estimated_prompt_tokens,
    )
    _recorder.record(
        record,
        question=question,
        run_id=current_run_id(),
        status="rejected",
        error=error,
    )
