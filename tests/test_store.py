"""Tests for SQLite persistence: the new schema, the migration, and the readers.

The migration test matters most. Week 5 added columns to a table that already
holds data on disk, and ``CREATE TABLE IF NOT EXISTS`` silently does nothing to
an existing table — so without the ``ALTER TABLE`` pass the new writes would
fail against any database created by the Week 4 code. This asserts that an old
database upgrades in place and keeps its rows.
"""
from __future__ import annotations

import json
import sqlite3

import pytest

from src.pipeline.models import Answer, LLMCallRecord
from src.pipeline.settings import RunSummary
from src.pipeline.store import (
    SCHEMA_VERSION,
    begin_run,
    connect,
    fetch_answers,
    fetch_calls,
    fetch_runs,
    finalise_run,
    usage_totals,
    write_answers,
    write_call,
    write_run,
)

#: The exact ``answers``/``runs`` schema shipped in Week 4, for the migration test.
WEEK4_SCHEMA = """
CREATE TABLE runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, started_at REAL NOT NULL,
    elapsed_seconds REAL NOT NULL, n_questions INTEGER NOT NULL,
    n_succeeded INTEGER NOT NULL, n_retries_total INTEGER NOT NULL,
    total_cost_usd REAL NOT NULL, fail_rate REAL NOT NULL, use_fake INTEGER NOT NULL
);
CREATE TABLE answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL,
    question TEXT NOT NULL, answer TEXT NOT NULL, cost_usd REAL NOT NULL,
    retries INTEGER NOT NULL DEFAULT 0, model TEXT, confidence REAL,
    sources_json TEXT, ts REAL NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);
"""


def summary(**overrides) -> RunSummary:
    base = dict(
        started_at=1000.0, elapsed_seconds=2.5, n_questions=3, n_succeeded=2,
        n_failed=1, n_rejected=0, n_retries_total=1, total_cost_usd=0.004,
        total_prompt_tokens=30, total_completion_tokens=60, total_tokens=90,
        fail_rate=0.0, use_fake=False, model="gpt-4o-mini", streamed=True, structured=True,
    )
    base.update(overrides)
    return RunSummary(**base)


def answer(**overrides) -> Answer:
    base = dict(
        question="What is RAG?", text="Retrieval plus generation.", cost_usd=0.002,
        retries=0, confidence=0.9, sources=["docs/rag.md"], sentiment="neutral",
        translation="Recuperación más generación.", translation_language="Spanish",
        finish_reason="tool_calls", prompt_tokens=15, completion_tokens=30,
        total_tokens=45, model="gpt-4o-mini", model_version="gpt-4o-mini-2024-07-18",
        request_id="chatcmpl-x", latency_ms=812.5, streamed=True, structured=True,
    )
    base.update(overrides)
    return Answer(**base)


@pytest.fixture
def db(tmp_path):
    """A fresh database at the current schema version."""
    con = connect(tmp_path / "test.db")
    yield con
    con.close()


# ─────────────────────────────────────────────────────────────────────────────
# Schema
# ─────────────────────────────────────────────────────────────────────────────
def test_schema_creates_all_three_tables(db):
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"runs", "answers", "llm_calls", "schema_meta"} <= tables
    assert db.execute("SELECT value FROM schema_meta WHERE key='version'").fetchone()[0] == str(
        SCHEMA_VERSION
    )


def test_answers_round_trip_every_structured_field(db):
    """Confidence, sentiment and translation must survive persistence."""
    run_id = write_run(db, summary())
    write_answers(db, run_id, [answer()])

    row = fetch_answers(db, run_id)[0]
    assert row["sentiment"] == "neutral"
    assert row["translation"] == "Recuperación más generación."
    assert row["translation_language"] == "Spanish"
    assert row["confidence"] == 0.9
    assert row["finish_reason"] == "tool_calls"
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (15, 30, 45)
    assert row["model_version"] == "gpt-4o-mini-2024-07-18"
    assert json.loads(row["sources_json"]) == ["docs/rag.md"]
    assert row["streamed"] == 1 and row["structured"] == 1


def test_llm_calls_stores_usage_finish_reason_and_content(db):
    """The assignment's three mandated fields, persisted."""
    record = LLMCallRecord(
        request_id="chatcmpl-abc", model="gpt-4o-mini", model_version="gpt-4o-mini-2024-07-18",
        content="The answer text.", finish_reason="stop",
        prompt_tokens=11, completion_tokens=22, total_tokens=33,
        cost_usd=0.0001, latency_ms=500.0, confidence=0.8, sentiment="positive",
    )
    write_call(db, record, question="Why?")

    row = fetch_calls(db)[0]
    assert row["content"] == "The answer text."
    assert row["finish_reason"] == "stop"
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (11, 22, 33)
    assert row["question"] == "Why?"
    assert row["status"] == "ok"


def test_rejected_calls_are_recorded_with_zero_usage(db):
    """A refused call cost nothing, and the row must say so."""
    write_call(
        db,
        LLMCallRecord(model="gpt-4o-mini", content="", estimated_prompt_tokens=9000),
        question="a huge prompt",
        status="rejected",
        error="prompt-token guard rejected the call",
    )
    row = fetch_calls(db, status="rejected")[0]
    assert row["total_tokens"] == 0 and row["cost_usd"] == 0.0
    assert row["estimated_prompt_tokens"] == 9000
    assert "guard rejected" in row["error"]


def test_usage_totals_counts_every_call_including_failures(db):
    """Failed calls burned tokens too; a total that skipped them would understate."""
    write_call(db, LLMCallRecord(model="gpt-4o-mini", prompt_tokens=10, completion_tokens=20,
                                 total_tokens=30, cost_usd=0.001, latency_ms=100.0))
    write_call(db, LLMCallRecord(model="gpt-4o-mini", prompt_tokens=5, completion_tokens=5,
                                 total_tokens=10, cost_usd=0.0005, latency_ms=300.0),
               status="error", error="truncated")
    write_call(db, LLMCallRecord(model="gpt-4o-mini"), status="rejected", error="too big")

    totals = usage_totals(db)
    assert totals["n_calls"] == 3
    assert totals["total_tokens"] == 40
    assert totals["cost_usd"] == pytest.approx(0.0015)
    assert totals["n_errors"] == 1 and totals["n_rejected"] == 1
    assert totals["avg_latency_ms"] == pytest.approx(400 / 3)


# ─────────────────────────────────────────────────────────────────────────────
# Run lifecycle
# ─────────────────────────────────────────────────────────────────────────────
def test_begin_run_then_finalise_run(db):
    """The id exists before the calls; the counters arrive after."""
    config = type("C", (), dict(fail_rate=0.0, use_fake=False, model="gpt-4o-mini",
                                enable_streaming=True, use_structured_output=True))()
    run_id = begin_run(db, config, started_at=1234.5)

    opened = fetch_runs(db)[0]
    assert opened["id"] == run_id
    assert opened["started_at"] == 1234.5
    assert opened["n_questions"] == 0  # not answered yet — a crash would leave this visible

    finalise_run(db, run_id, summary())
    closed = fetch_runs(db)[0]
    assert closed["n_questions"] == 3
    assert closed["n_succeeded"] == 2 and closed["n_failed"] == 1
    assert closed["total_tokens"] == 90


def test_calls_link_back_to_their_run(db):
    config = type("C", (), dict(fail_rate=0.0, use_fake=True, model="gpt-4o-mini",
                                enable_streaming=False, use_structured_output=False))()
    run_id = begin_run(db, config, started_at=1.0)
    write_call(db, LLMCallRecord(model="gpt-4o-mini", content="x"), run_id=run_id)

    assert fetch_calls(db)[0]["run_id"] == run_id


# ─────────────────────────────────────────────────────────────────────────────
# Migration
# ─────────────────────────────────────────────────────────────────────────────
def test_week4_database_upgrades_in_place(tmp_path):
    """An existing Week 4 database gains the new columns and keeps its rows."""
    path = tmp_path / "legacy.db"
    legacy = sqlite3.connect(path)
    legacy.executescript(WEEK4_SCHEMA)
    legacy.execute("INSERT INTO runs VALUES (1, 100.0, 2.0, 3, 3, 0, 0.01, 0.0, 1)")
    legacy.execute(
        "INSERT INTO answers VALUES (1, 1, 'old question', 'old answer', 0.01, 0, "
        "'gpt-4o-mini', 0.9, '[]', 100.0)"
    )
    legacy.commit()
    legacy.close()

    con = connect(path)

    # The pre-existing row is intact, and readable through the new reader.
    old = fetch_answers(con)[0]
    assert old["question"] == "old question" and old["answer"] == "old answer"
    assert old["confidence"] == 0.9

    # New columns exist and default sensibly on the old row.
    assert old["sentiment"] is None
    assert old["translation"] is None
    assert old["prompt_tokens"] == 0
    assert old["streamed"] == 0

    # And the new table is there.
    assert con.execute("SELECT name FROM sqlite_master WHERE name='llm_calls'").fetchone()

    # A Week 5 write now succeeds against the upgraded database.
    write_answers(con, 1, [answer()])
    assert fetch_answers(con)[0]["sentiment"] == "neutral"
    con.close()


def test_migration_is_idempotent(tmp_path):
    """Connecting repeatedly must not re-add columns or raise."""
    path = tmp_path / "repeat.db"
    for _ in range(3):
        con = connect(path)
        con.close()

    con = connect(path)
    columns = [row[1] for row in con.execute("PRAGMA table_info(answers)")]
    assert len(columns) == len(set(columns))  # no duplicates
    con.close()
