"""Golden-set loading and validation.

This is the cleaned-up output of the Week 5 `golden_set_demo.ipynb` notebook —
the loader you'd write interactively there *is* this file, minus the demo's
print statements and inline scratch cells.

Why a golden set exists at all: `eval_problem_demo.ipynb` (the companion
notebook) shows that `assert answer == expected` fails on every LLM response —
including the correct ones — because two honestly-correct answers are rarely
identical strings. The fix is to stop testing for identity and start testing
for properties (does it state the right facts? does it stay grounded in the
source? is it reasonably concise?). A golden set is what makes that possible at
scale: instead of hand-coding "does it say 3 days AND mention a manager" once
per question, each question's facts live in data — one `GoldenEntry` — so a
single, question-agnostic judge (`src/eval/judge.py`, Week 6) can read the facts
from the entry rather than having them baked into Python.

Sizing and sourcing (from the demo, worth repeating where the code lives):
20 entries is the floor, 50 is genuinely trustworthy, 100+ is serious
evaluation. Source questions from real user queries first, a domain expert
second, your own honest guesses third — and never curate questions to make the
system look good. A flattering golden set turns every KPI computed against it
into a comforting lie. Aim for a roughly 14/4/2 mix of happy-path, harder
(multi-hop), and edge (the honest answer is "that's not in the docs") entries —
the edge entries are what catch hallucination, so a set with none of them is
blind to the failure mode that matters most.
"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError


class GoldenEntry(BaseModel):
    """One row of ground truth: a question, and what a great answer looks like.

    `ideal_answer` may be a full reference answer or a short properties spec
    (e.g. "Must state the 3-day limit and mention manager approval; under 40
    words.") — both are valid styles; which one to use is a per-entry judgment
    call, not something this model enforces.
    """

    id: str
    question: str = Field(min_length=1, description="A real user-style question.")
    ideal_answer: str = Field(min_length=1, description="What a great answer looks like.")
    notes: str = Field(default="", description="Context for a human or judge — e.g. 'happy-path'.")
    must_mention: list[str] = Field(
        default_factory=list,
        description="Facts the answer must contain, e.g. ['3 days', 'manager approval'].",
    )


class GoldenSetError(Exception):
    """Raised when a golden-set file fails to load.

    Carries the offending line number so a malformed entry fails loudly and
    points straight at the fix, rather than surfacing as a bare
    `JSONDecodeError` or `ValidationError` with no location — the whole point
    of validating on load, per the demo notebook, is that a broken golden set
    fails *now*, not silently, three eval runs later.
    """


def load_golden(path: str | Path) -> list[GoldenEntry]:
    """Read a `.jsonl` golden set, validating every line.

    Blank lines are skipped (a trailing newline is not a malformed entry).
    Every non-blank line must parse as JSON and validate against
    :class:`GoldenEntry`; either failure raises :class:`GoldenSetError` naming
    the file and line number, so one bad entry doesn't quietly drop an
    evaluation question — it stops the whole load.

    Parameters
    ----------
    path:
        Path to a JSONL file, one `GoldenEntry`-shaped object per line.

    Returns
    -------
    list[GoldenEntry]
        Entries in file order.

    Raises
    ------
    GoldenSetError
        A line was not valid JSON, or did not match the `GoldenEntry` schema.
    """
    entries: list[GoldenEntry] = []
    with open(path, encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GoldenSetError(f"{path}:{line_no}: invalid JSON — {exc}") from exc
            try:
                entries.append(GoldenEntry(**data))
            except ValidationError as exc:
                raise GoldenSetError(f"{path}:{line_no}: invalid golden entry — {exc}") from exc
    return entries
