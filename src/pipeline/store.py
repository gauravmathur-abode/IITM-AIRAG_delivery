"""SQLite persistence — runs, answers, and one row per API call.

Schema
------
``runs``
    One row per pipeline execution. Cost and token totals for the run.
``answers``
    One row per answered question, including the structured-output fields and a
    flattened copy of the call's usage.
``llm_calls``
    One row per **OpenAI API call**, including calls the pre-call guard refused
    to make and calls that failed. This is the table the assignment's
    observability requirement lands in: content, finish reason and the full
    usage block, kept for every call rather than only for the ones that produced
    an answer.

Why ``llm_calls`` is separate from ``answers``
----------------------------------------------
They count different things. A question answered on the third attempt is one
``answers`` row and three ``llm_calls`` rows; a question the guard rejected is
one ``llm_calls`` row and no ``answers`` row at all. Folding them together would
make "how many calls did we make" unanswerable — which is precisely the question
a cost or a rate-limit investigation starts from.

Migration
---------
Week 5 added columns to ``answers``. Databases written by the Week 4 code still
exist, so :func:`connect` runs :func:`_migrate`, which reads ``PRAGMA
table_info`` and issues ``ALTER TABLE … ADD COLUMN`` for anything missing. New
columns are nullable or defaulted, so old rows stay readable and the upgrade
needs no dump-and-reload. ``schema_meta`` records the version applied.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

from .logging_config import get_logger
from .models import Answer, LLMCallRecord
from .settings import RunSummary

log = get_logger()

#: Bump when the schema changes, and add the columns to ``_EXPECTED_COLUMNS``.
SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at               REAL    NOT NULL,
    elapsed_seconds          REAL    NOT NULL,
    n_questions              INTEGER NOT NULL,
    n_succeeded              INTEGER NOT NULL,
    n_failed                 INTEGER NOT NULL DEFAULT 0,
    n_rejected               INTEGER NOT NULL DEFAULT 0,   -- refused by the pre-call guard
    n_retries_total          INTEGER NOT NULL,
    total_cost_usd           REAL    NOT NULL,
    total_prompt_tokens      INTEGER NOT NULL DEFAULT 0,
    total_completion_tokens  INTEGER NOT NULL DEFAULT 0,
    total_tokens             INTEGER NOT NULL DEFAULT 0,
    fail_rate                REAL    NOT NULL,
    use_fake                 INTEGER NOT NULL,             -- 0/1: SQLite has no native bool
    model                    TEXT,
    streamed                 INTEGER NOT NULL DEFAULT 0,
    structured               INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS answers (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id                INTEGER NOT NULL,
    question              TEXT    NOT NULL,
    answer                TEXT    NOT NULL,
    cost_usd              REAL    NOT NULL,
    retries               INTEGER NOT NULL DEFAULT 0,
    model                 TEXT,
    model_version         TEXT,                            -- dated snapshot that served it
    request_id            TEXT,                            -- provider completion id
    confidence            REAL,
    sources_json          TEXT,                            -- JSON-encoded list
    sentiment             TEXT,
    translation           TEXT,
    translation_language  TEXT,
    finish_reason         TEXT,
    prompt_tokens         INTEGER NOT NULL DEFAULT 0,
    completion_tokens     INTEGER NOT NULL DEFAULT 0,
    total_tokens          INTEGER NOT NULL DEFAULT 0,
    latency_ms            REAL    NOT NULL DEFAULT 0,
    streamed              INTEGER NOT NULL DEFAULT 0,
    structured            INTEGER NOT NULL DEFAULT 0,
    ts                    REAL    NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id                   INTEGER,                      -- NULL for ad-hoc UI calls
    request_id               TEXT,
    model                    TEXT    NOT NULL,
    model_version            TEXT,
    system_fingerprint       TEXT,
    question                 TEXT,
    content                  TEXT,                         -- REQUIRED: the content
    finish_reason            TEXT,                         -- REQUIRED: the finish reason
    prompt_tokens            INTEGER NOT NULL DEFAULT 0,   -- REQUIRED: the usage block
    completion_tokens        INTEGER NOT NULL DEFAULT 0,
    total_tokens             INTEGER NOT NULL DEFAULT 0,
    cached_tokens            INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens         INTEGER NOT NULL DEFAULT 0,
    estimated_prompt_tokens  INTEGER NOT NULL DEFAULT 0,   -- pre-call tiktoken estimate
    cost_usd                 REAL    NOT NULL DEFAULT 0,
    latency_ms               REAL    NOT NULL DEFAULT 0,
    streamed                 INTEGER NOT NULL DEFAULT 0,
    structured               INTEGER NOT NULL DEFAULT 0,
    is_fake                  INTEGER NOT NULL DEFAULT 0,
    confidence               REAL,
    sentiment                TEXT,
    translation              TEXT,
    translation_language     TEXT,
    sources_json             TEXT,
    status                   TEXT    NOT NULL DEFAULT 'ok', -- ok | rejected | error
    error                    TEXT,                          -- message when status != 'ok'
    ts                       REAL    NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE INDEX IF NOT EXISTS idx_answers_run     ON answers(run_id);
CREATE INDEX IF NOT EXISTS idx_calls_run       ON llm_calls(run_id);
CREATE INDEX IF NOT EXISTS idx_calls_ts        ON llm_calls(ts);
CREATE INDEX IF NOT EXISTS idx_calls_status    ON llm_calls(status);
"""

#: Columns added after v1, checked on every connect so pre-Week-5 databases
#: upgrade in place. ``CREATE TABLE IF NOT EXISTS`` will not add a column to a
#: table that already exists, so this list is what actually performs the upgrade.
_EXPECTED_COLUMNS: dict[str, dict[str, str]] = {
    "runs": {
        "n_failed": "INTEGER NOT NULL DEFAULT 0",
        "n_rejected": "INTEGER NOT NULL DEFAULT 0",
        "total_prompt_tokens": "INTEGER NOT NULL DEFAULT 0",
        "total_completion_tokens": "INTEGER NOT NULL DEFAULT 0",
        "total_tokens": "INTEGER NOT NULL DEFAULT 0",
        "model": "TEXT",
        "streamed": "INTEGER NOT NULL DEFAULT 0",
        "structured": "INTEGER NOT NULL DEFAULT 0",
    },
    "answers": {
        "model_version": "TEXT",
        "request_id": "TEXT",
        "sentiment": "TEXT",
        "translation": "TEXT",
        "translation_language": "TEXT",
        "finish_reason": "TEXT",
        "prompt_tokens": "INTEGER NOT NULL DEFAULT 0",
        "completion_tokens": "INTEGER NOT NULL DEFAULT 0",
        "total_tokens": "INTEGER NOT NULL DEFAULT 0",
        "latency_ms": "REAL NOT NULL DEFAULT 0",
        "streamed": "INTEGER NOT NULL DEFAULT 0",
        "structured": "INTEGER NOT NULL DEFAULT 0",
    },
}


def _existing_columns(con: sqlite3.Connection, table: str) -> set[str]:
    """Return the column names currently present on ``table``."""
    return {row[1] for row in con.execute(f"PRAGMA table_info({table})")}


def _migrate(con: sqlite3.Connection) -> list[str]:
    """Add any missing columns in place. Returns the ``table.column`` names added.

    Idempotent: on an up-to-date database it issues only ``PRAGMA`` reads and
    returns an empty list, so it is safe to run on every connect.
    """
    added: list[str] = []
    for table, columns in _EXPECTED_COLUMNS.items():
        present = _existing_columns(con, table)
        for name, ddl in columns.items():
            if name not in present:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
                added.append(f"{table}.{name}")
    if added:
        con.commit()
        log.info(
            "schema_migrated",
            extra={"data": {"event": "migration", "added_columns": added, "version": SCHEMA_VERSION}},
        )
    return added


def connect(path: str | Path = "results.db") -> sqlite3.Connection:
    """Open (or create) the database, ensure the schema is current, return it.

    Foreign keys are enabled explicitly — SQLite leaves them off by default, so
    the ``REFERENCES`` clauses above are decorative without this.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    _migrate(con)
    con.execute(
        "INSERT INTO schema_meta (key, value) VALUES ('version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(SCHEMA_VERSION),),
    )
    con.commit()
    return con


# ─────────────────────────────────────────────────────────────────────────────
# Writers
# ─────────────────────────────────────────────────────────────────────────────
def begin_run(con: sqlite3.Connection, settings: "Any", started_at: float) -> int:
    """Open a ``runs`` row *before* the first call, and return its id.

    The id has to exist up front: every ``llm_calls`` row references the run that
    made it, and the calls happen long before there is a summary to write. So the
    row is opened with zeroed counters and completed by :func:`finalise_run`.

    A useful side effect — a run that crashes mid-flight leaves its row behind
    with ``n_questions = 0``, which is visible evidence that it started and never
    finished. A row written only on success would leave nothing at all.
    """
    cur = con.execute(
        """
        INSERT INTO runs (
            started_at, elapsed_seconds, n_questions, n_succeeded, n_failed, n_rejected,
            n_retries_total, total_cost_usd, fail_rate, use_fake, model, streamed, structured
        ) VALUES (?, 0, 0, 0, 0, 0, 0, 0.0, ?, ?, ?, ?, ?)
        """,
        (
            started_at,
            settings.fail_rate,
            int(settings.use_fake),
            settings.model,
            int(settings.enable_streaming),
            int(settings.use_structured_output),
        ),
    )
    con.commit()
    return cur.lastrowid


def finalise_run(con: sqlite3.Connection, run_id: int, summary: RunSummary) -> None:
    """Fill in the counters on a run opened by :func:`begin_run`."""
    con.execute(
        """
        UPDATE runs SET
            elapsed_seconds = ?, n_questions = ?, n_succeeded = ?, n_failed = ?,
            n_rejected = ?, n_retries_total = ?, total_cost_usd = ?,
            total_prompt_tokens = ?, total_completion_tokens = ?, total_tokens = ?
        WHERE id = ?
        """,
        (
            summary.elapsed_seconds,
            summary.n_questions,
            summary.n_succeeded,
            summary.n_failed,
            summary.n_rejected,
            summary.n_retries_total,
            summary.total_cost_usd,
            summary.total_prompt_tokens,
            summary.total_completion_tokens,
            summary.total_tokens,
            run_id,
        ),
    )
    con.commit()


def write_run(con: sqlite3.Connection, summary: RunSummary) -> int:
    """Insert one complete ``runs`` row. Returns the new id.

    Used where the whole summary is known up front. The batch pipeline uses the
    :func:`begin_run` / :func:`finalise_run` pair instead, because it needs the id
    before the summary exists.
    """
    cur = con.execute(
        """
        INSERT INTO runs (
            started_at, elapsed_seconds, n_questions, n_succeeded, n_failed, n_rejected,
            n_retries_total, total_cost_usd, total_prompt_tokens, total_completion_tokens,
            total_tokens, fail_rate, use_fake, model, streamed, structured
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            summary.started_at,
            summary.elapsed_seconds,
            summary.n_questions,
            summary.n_succeeded,
            summary.n_failed,
            summary.n_rejected,
            summary.n_retries_total,
            summary.total_cost_usd,
            summary.total_prompt_tokens,
            summary.total_completion_tokens,
            summary.total_tokens,
            summary.fail_rate,
            int(summary.use_fake),
            summary.model,
            int(summary.streamed),
            int(summary.structured),
        ),
    )
    con.commit()
    return cur.lastrowid


def write_answers(con: sqlite3.Connection, run_id: int, answers: Iterable[Answer]) -> int:
    """Bulk-insert the answers for a run. Returns the number of rows inserted."""
    ts = time.time()
    rows = [
        (
            run_id,
            a.question,
            a.text,
            a.cost_usd,
            a.retries,
            a.model,
            a.model_version,
            a.request_id,
            a.confidence,
            json.dumps(a.sources),
            a.sentiment,
            a.translation,
            a.translation_language,
            a.finish_reason,
            a.prompt_tokens,
            a.completion_tokens,
            a.total_tokens,
            a.latency_ms,
            int(a.streamed),
            int(a.structured),
            ts,
        )
        for a in answers
    ]
    con.executemany(
        """
        INSERT INTO answers (
            run_id, question, answer, cost_usd, retries, model, model_version, request_id,
            confidence, sources_json, sentiment, translation, translation_language,
            finish_reason, prompt_tokens, completion_tokens, total_tokens, latency_ms,
            streamed, structured, ts
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    con.commit()
    return len(rows)


def write_call(
    con: sqlite3.Connection,
    record: LLMCallRecord,
    *,
    question: str | None = None,
    run_id: int | None = None,
    status: str = "ok",
    error: str | None = None,
) -> int:
    """Persist one API call. Returns the new ``llm_calls`` row id.

    Parameters
    ----------
    record:
        The call's observability record.
    question:
        The question that prompted the call, for joining back to intent.
    run_id:
        Owning batch run, or ``None`` for an ad-hoc call from the UI.
    status:
        ``'ok'``, ``'rejected'`` (the guard refused it) or ``'error'``.
    error:
        Message when ``status`` is not ``'ok'``.
    """
    cur = con.execute(
        """
        INSERT INTO llm_calls (
            run_id, request_id, model, model_version, system_fingerprint, question,
            content, finish_reason, prompt_tokens, completion_tokens, total_tokens,
            cached_tokens, reasoning_tokens, estimated_prompt_tokens, cost_usd, latency_ms,
            streamed, structured, is_fake, confidence, sentiment, translation,
            translation_language, sources_json, status, error, ts
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            record.request_id,
            record.model,
            record.model_version,
            record.system_fingerprint,
            question,
            record.content,
            record.finish_reason,
            record.prompt_tokens,
            record.completion_tokens,
            record.total_tokens,
            record.cached_tokens,
            record.reasoning_tokens,
            record.estimated_prompt_tokens,
            record.cost_usd,
            record.latency_ms,
            int(record.streamed),
            int(record.structured),
            int(record.is_fake),
            record.confidence,
            record.sentiment,
            record.translation,
            record.translation_language,
            json.dumps(record.sources),
            status,
            error,
            record.ts,
        ),
    )
    con.commit()
    return cur.lastrowid


def write_rejection(
    con: sqlite3.Connection,
    question: str,
    model: str,
    error: str,
    *,
    estimated_prompt_tokens: int = 0,
    run_id: int | None = None,
) -> int:
    """Record a call the guard refused to make.

    A rejection is a decision worth keeping: it is the evidence that the guard
    is doing something, and it is what a "why did this question never get
    answered" investigation needs. Stored with ``status='rejected'`` and zeroed
    usage, since no tokens were ever billed.
    """
    record = LLMCallRecord(
        model=model,
        content="",
        finish_reason=None,
        estimated_prompt_tokens=estimated_prompt_tokens,
    )
    return write_call(con, record, question=question, run_id=run_id, status="rejected", error=error)


# ─────────────────────────────────────────────────────────────────────────────
# Readers
# ─────────────────────────────────────────────────────────────────────────────
def _rows_to_dicts(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
    """Convert a cursor into a list of dicts keyed by column name."""
    columns = [d[0] for d in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def fetch_runs(con: sqlite3.Connection, limit: int = 50) -> list[dict[str, Any]]:
    """Return recent runs, newest first."""
    return _rows_to_dicts(con.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)))


def fetch_answers(
    con: sqlite3.Connection, run_id: int | None = None, limit: int = 200
) -> list[dict[str, Any]]:
    """Return recent answers, optionally filtered to one run."""
    if run_id is None:
        return _rows_to_dicts(
            con.execute("SELECT * FROM answers ORDER BY id DESC LIMIT ?", (limit,))
        )
    return _rows_to_dicts(
        con.execute(
            "SELECT * FROM answers WHERE run_id = ? ORDER BY id DESC LIMIT ?", (run_id, limit)
        )
    )


def fetch_calls(
    con: sqlite3.Connection, limit: int = 200, status: str | None = None
) -> list[dict[str, Any]]:
    """Return recent API calls, newest first, optionally filtered by status."""
    if status is None:
        return _rows_to_dicts(
            con.execute("SELECT * FROM llm_calls ORDER BY id DESC LIMIT ?", (limit,))
        )
    return _rows_to_dicts(
        con.execute(
            "SELECT * FROM llm_calls WHERE status = ? ORDER BY id DESC LIMIT ?", (status, limit)
        )
    )


def usage_totals(con: sqlite3.Connection) -> dict[str, Any]:
    """Aggregate lifetime usage across every recorded call.

    Reads ``llm_calls`` rather than ``answers`` so retried and failed calls are
    counted — they cost real tokens, and a total that ignored them would
    understate the bill.
    """
    row = con.execute(
        """
        SELECT COUNT(*),
               COALESCE(SUM(prompt_tokens), 0),
               COALESCE(SUM(completion_tokens), 0),
               COALESCE(SUM(total_tokens), 0),
               COALESCE(SUM(cost_usd), 0.0),
               COALESCE(AVG(latency_ms), 0.0),
               COALESCE(SUM(status = 'rejected'), 0),
               COALESCE(SUM(status = 'error'), 0)
        FROM llm_calls
        """
    ).fetchone()
    return {
        "n_calls": row[0],
        "prompt_tokens": row[1],
        "completion_tokens": row[2],
        "total_tokens": row[3],
        "cost_usd": row[4],
        "avg_latency_ms": row[5],
        "n_rejected": row[6],
        "n_errors": row[7],
    }
