"""LLM-as-judge — score a candidate answer against a golden entry on a rubric.

This is the productionized output of `judge_demo.ipynb`: the same rubric, tool
schema, and scoring logic, wired to this repo's `GoldenEntry`
(`src/eval/golden.py`) instead of a bare dict, and made async to match the
rest of `src.pipeline`.

Why a *strong* judge, and why gpt-4o specifically
--------------------------------------------------
Judging is harder than answering — the judge has to tell a subtly wrong answer
from a right one. A cheap judge can't, and a cheap judge that's confidently
wrong is worse than no judge, because its numbers get trusted anyway. So
capstone answers are produced by `gpt-4o-mini`
(`src.pipeline.settings.Settings.model`) and judged by `gpt-4o`.
`JUDGE_MODEL` is a module constant, not a `Settings` field, on purpose — there
is no configuration path that lets the judge quietly degrade to the answer
model. That degradation is also how *self bias* creeps in (see the module
docstring in `pairwise.py`): a judge tends to favor answers written in its own
model's style, so judging with a model different from — and stronger than —
whichever model wrote the candidate is a bias mitigation, not just a quality
preference.

Why 1-4, not 1-10
------------------
A coarse scale trades false precision for reliability: a judge can reliably
tell Poor from Good, but cannot reliably defend a 7 versus an 8. `JUDGE_TOOL`
enforces the 1-4 bound server-side; `JudgeScore` enforces it again on the way
back out, so a malformed score fails loudly rather than silently propagating
into an aggregate.

The judge is not gospel
-------------------------
Read `JudgeScore.reasoning`, don't just trust the numbers — it exists
precisely so a human can spot-check roughly 10% of scores by hand. Two
disciplines keep a judge honest: a strong model (hard-coded here) and
spot-checking (nothing in code can do that part for you).
"""
from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from ._client import get_eval_client
from .golden import GoldenEntry

#: The strong model judging is always run with. Never fall back to the
#: capstone's answer model (gpt-4o-mini) — see the module docstring.
JUDGE_MODEL = "gpt-4o"

RUBRIC = """You are a strict, fair evaluator of answers from a question-answering assistant.
Score the CANDIDATE answer against the IDEAL answer on three dimensions, each 1-4:

- accuracy    : are the facts correct and complete versus the ideal? (1 Poor .. 4 Excellent)
- groundedness: is it supported by the ideal/source, with nothing invented or contradictory?
- format      : is it clear, appropriately concise, and well-structured?

Scale: 1 = Poor, 2 = OK, 3 = Good, 4 = Excellent.
Be strict on accuracy: an answer that omits a key fact or contradicts the ideal cannot score above 2.
Return your scores and a one-paragraph reasoning that names specific facts."""

JUDGE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_scores",
        "description": "Submit rubric scores and reasoning for the candidate answer.",
        "parameters": {
            "type": "object",
            "properties": {
                "accuracy": {"type": "integer", "minimum": 1, "maximum": 4},
                "groundedness": {"type": "integer", "minimum": 1, "maximum": 4},
                "format": {"type": "integer", "minimum": 1, "maximum": 4},
                "reasoning": {"type": "string"},
            },
            "required": ["accuracy", "groundedness", "format", "reasoning"],
        },
    },
}


class JudgeScore(BaseModel):
    """One judge verdict.

    Bounds are enforced twice — once server-side in `JUDGE_TOOL`'s own schema,
    again here on the way back out — so a malformed score from either path
    fails loudly instead of silently propagating into an aggregate.
    """

    accuracy: int = Field(ge=1, le=4)
    groundedness: int = Field(ge=1, le=4)
    format: int = Field(ge=1, le=4)
    reasoning: str


def build_messages(question: str, ideal: str, candidate: str) -> list[dict[str, str]]:
    """Build the judge's messages: the rubric as system, the three texts as user content."""
    user = (
        f"QUESTION:\n{question}\n\n"
        f"IDEAL ANSWER:\n{ideal}\n\n"
        f"CANDIDATE ANSWER:\n{candidate}"
    )
    return [{"role": "system", "content": RUBRIC}, {"role": "user", "content": user}]


def _fake_judge(question: str, ideal: str, candidate: str, must_mention: list[str]) -> JudgeScore:
    """Deterministic, offline stand-in — substring-based, not meaning-based.

    Exists so tests and demos run free and reproducibly. It is intentionally
    fooled by a candidate that contains the required words while asserting
    their opposite (e.g. "You may NOT work remotely 3 days a week.") — that's
    the exercise the source notebook poses (`judge_demo.ipynb` §6.2): the fake
    judge is substring-based and gets it wrong; a real gpt-4o judge reads for
    meaning and should catch it. Don't "fix" this to be smarter — a smarter
    fake would stop demonstrating the gap it exists to show.

    `question` is accepted to match the real judge's signature but unused —
    the fake path only ever looks at `candidate` and `must_mention`.
    """
    del question, ideal  # unused: the fake path only inspects the candidate text
    c = candidate.lower()
    hits = [m for m in must_mention if m.lower() in c]
    contradicts = any(p in c for p in ["no limit", "unlimited", "whenever you like", "any day"])
    accuracy = 1 if contradicts else (4 if len(hits) == len(must_mention) else 2)
    grounded = 1 if contradicts else 4
    fmt = 4 if len(candidate.split()) <= 40 else 3
    reasoning = (
        f"Mentions {len(hits)}/{len(must_mention)} required facts {hits}. "
        + ("Contradicts the policy (states there is no limit). " if contradicts else "")
        + ("Missing a required fact. " if hits and len(hits) < len(must_mention) else "")
    )
    return JudgeScore(
        accuracy=accuracy, groundedness=grounded, format=fmt, reasoning=reasoning.strip()
    )


async def judge(
    entry: GoldenEntry, candidate: str, *, use_fake: bool = False, client: Any | None = None
) -> JudgeScore:
    """Score `candidate` against `entry` on accuracy, groundedness and format.

    Parameters
    ----------
    entry:
        The golden entry to judge against — supplies the question, ideal
        answer, and the facts a correct answer must mention.
    candidate:
        The answer being scored — from your pipeline, or anyone else's.
    use_fake:
        Route to the offline substring-based judge instead of calling the API.
        Independent of `Settings.use_fake` on the answer pipeline: you can
        judge fake answers for real, or real answers with the fake judge,
        while iterating on this module without spending a key.
    client:
        Inject an `AsyncOpenAI`-shaped client (tests use this). Defaults to
        the shared process-wide client from `_client.get_eval_client`.

    Returns
    -------
    JudgeScore
    """
    if use_fake:
        return _fake_judge(entry.question, entry.ideal_answer, candidate, entry.must_mention)

    client = client or get_eval_client()
    response = await client.chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0,  # judging should be as consistent as possible
        messages=build_messages(entry.question, entry.ideal_answer, candidate),
        tools=[JUDGE_TOOL],
        tool_choice={"type": "function", "function": {"name": "submit_scores"}},
    )
    data = json.loads(response.choices[0].message.tool_calls[0].function.arguments)
    return JudgeScore(**data)
