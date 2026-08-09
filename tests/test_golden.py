"""Tests for src.eval.golden — the loader/validator from golden_set_demo.ipynb.

Each test traces back to a specific claim the notebook makes: that blank lines
are skipped, that a malformed line fails loudly with its line number, and that
`must_mention` must be a list, not a string (the notebook's own "break the
validator" exercise, §6.2).
"""
from __future__ import annotations

import json

import pytest

from src.eval.golden import GoldenEntry, GoldenSetError, load_golden


def write_jsonl(path, entries: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")


def test_loads_valid_entries_in_file_order(tmp_path):
    path = tmp_path / "golden.jsonl"
    write_jsonl(
        path,
        [
            {
                "id": "g001",
                "question": "How many days can I work remotely?",
                "ideal_answer": "Up to 3 days per week, with manager approval.",
                "notes": "happy-path",
                "must_mention": ["3 days", "manager approval"],
            },
            {
                "id": "g019",
                "question": "Can I work remotely from another country for a month?",
                "ideal_answer": "The handbook doesn't cover this. Please contact HR.",
                "notes": "edge — answer is NOT in the docs",
                "must_mention": ["contact HR"],
            },
        ],
    )
    entries = load_golden(path)

    assert [e.id for e in entries] == ["g001", "g019"]
    assert isinstance(entries[0], GoldenEntry)
    assert entries[0].must_mention == ["3 days", "manager approval"]
    assert entries[1].notes.startswith("edge")


def test_optional_fields_default_sensibly(tmp_path):
    """`notes` and `must_mention` are optional per the schema table in the demo."""
    path = tmp_path / "golden.jsonl"
    write_jsonl(path, [{"id": "g001", "question": "q?", "ideal_answer": "a."}])

    entry = load_golden(path)[0]
    assert entry.notes == ""
    assert entry.must_mention == []


def test_blank_and_whitespace_lines_are_skipped(tmp_path):
    path = tmp_path / "golden.jsonl"
    path.write_text(
        '\n{"id": "g001", "question": "q?", "ideal_answer": "a."}\n\n   \n',
        encoding="utf-8",
    )
    assert len(load_golden(path)) == 1


def test_two_entries_do_not_share_mutable_state():
    """A `list[str] = []` field must not be the SAME list across instances."""
    a = GoldenEntry(id="g001", question="q?", ideal_answer="a.")
    b = GoldenEntry(id="g002", question="q?", ideal_answer="a.")
    a.must_mention.append("oops")
    assert b.must_mention == []


def test_empty_question_is_rejected_with_the_offending_line(tmp_path):
    """Mirrors the demo's own validation-bites-back cell (§3, empty question)."""
    path = tmp_path / "golden.jsonl"
    write_jsonl(path, [{"id": "gBAD", "question": "", "ideal_answer": "something"}])

    with pytest.raises(GoldenSetError, match=r":1: invalid golden entry") as excinfo:
        load_golden(path)
    assert "question" in str(excinfo.value)


def test_missing_required_field_names_the_field(tmp_path):
    path = tmp_path / "golden.jsonl"
    write_jsonl(path, [{"id": "g001", "question": "q?"}])  # no ideal_answer

    with pytest.raises(GoldenSetError, match="ideal_answer"):
        load_golden(path)


def test_must_mention_as_a_string_is_rejected():
    """The notebook's own 'break the validator' exercise: wrong type, not just wrong value."""
    with pytest.raises(Exception):
        GoldenEntry(id="g001", question="q?", ideal_answer="a.", must_mention="3 days")


def test_malformed_json_line_is_rejected_with_the_offending_line(tmp_path):
    path = tmp_path / "golden.jsonl"
    path.write_text(
        '{"id": "g001", "question": "q?", "ideal_answer": "a."}\n'
        '{"id": "g002", "question": "q?"\n',  # missing closing brace
        encoding="utf-8",
    )
    with pytest.raises(GoldenSetError, match=r":2: invalid JSON"):
        load_golden(path)


def test_missing_file_raises_a_plain_file_error(tmp_path):
    """Not our error type — a missing file is an OS-level problem, not a bad entry."""
    with pytest.raises(FileNotFoundError):
        load_golden(tmp_path / "does_not_exist.jsonl")
