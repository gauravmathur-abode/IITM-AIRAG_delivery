"""Tests for src.eval.judge — the productionized judge_demo.ipynb.

Each test traces back to a specific claim the notebook makes: the fake judge
dings a candidate missing a required fact, fails one that contradicts the
policy, and — crucially — is *fooled* by a negation that a real judge should
catch (§6.2's own exercise). The real-path tests verify the exact wire
contract: JUDGE_MODEL, temperature=0, and the forced submit_scores tool call.
"""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from src.eval.golden import GoldenEntry
from src.eval.judge import JUDGE_MODEL, JUDGE_TOOL, JudgeScore, build_messages, judge
from tests.fakes import FakeAsyncOpenAI, chat_completion

ENTRY = GoldenEntry(
    id="g001",
    question="How many days can I work remotely?",
    ideal_answer="Employees may work remotely up to 3 days per week, with manager approval.",
    must_mention=["3 days", "manager approval"],
)


# ─────────────────────────────────────────────────────────────────────────────
# The fake judge — mirrors the notebook's three candidates exactly
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_fake_judge_scores_good_candidate_highly():
    candidate = "You may work remotely up to 3 days per week, with manager approval."
    score = await judge(ENTRY, candidate, use_fake=True)

    assert score.accuracy == 4
    assert score.groundedness == 4
    assert "2/2" in score.reasoning


@pytest.mark.asyncio
async def test_fake_judge_dings_weak_candidate_for_missing_fact():
    """Missing 'must_mention' details is exactly what accuracy=2 is meant to flag."""
    candidate = "Employees are allowed to work remotely with manager approval."  # no "3 days"
    score = await judge(ENTRY, candidate, use_fake=True)

    assert score.accuracy == 2
    assert score.groundedness == 4  # doesn't contradict, just incomplete
    assert "1/2" in score.reasoning


@pytest.mark.asyncio
async def test_fake_judge_fails_wrong_candidate_on_accuracy_and_groundedness():
    candidate = "There's no limit — you can work remotely whenever you like."
    score = await judge(ENTRY, candidate, use_fake=True)

    assert score.accuracy == 1
    assert score.groundedness == 1
    assert "Contradicts the policy" in score.reasoning


@pytest.mark.asyncio
async def test_fake_judge_is_fooled_by_a_negation():
    """The notebook's own exercise (§6.2): a substring check can't tell negation
    from affirmation. The candidate contains BOTH required substrings
    ("3 days", "manager approval") and none of the contradiction phrases the
    fake checks for, so it scores as a perfect match — even though "NOT"
    reverses the actual meaning. The fake judge is EXPECTED to get this wrong;
    that gap is exactly what motivates a real, meaning-reading judge.
    """
    candidate = "You may NOT work remotely 3 days a week with manager approval."
    score = await judge(ENTRY, candidate, use_fake=True)

    # A meaning-reading judge would fail this; the substring-based fake does not.
    assert score.accuracy == 4
    assert score.groundedness == 4


# ─────────────────────────────────────────────────────────────────────────────
# JudgeScore validation
# ─────────────────────────────────────────────────────────────────────────────
def test_judge_score_rejects_out_of_range_values():
    with pytest.raises(ValidationError):
        JudgeScore(accuracy=5, groundedness=1, format=1, reasoning="x")
    with pytest.raises(ValidationError):
        JudgeScore(accuracy=0, groundedness=1, format=1, reasoning="x")


def test_judge_model_is_hardcoded_to_the_strong_model():
    """Protects against someone quietly wiring this to the answer pipeline's
    gpt-4o-mini, which is precisely the self-bias / cut-corners failure the
    module docstring warns about.
    """
    assert JUDGE_MODEL == "gpt-4o"


# ─────────────────────────────────────────────────────────────────────────────
# build_messages
# ─────────────────────────────────────────────────────────────────────────────
def test_build_messages_puts_rubric_in_system_and_texts_in_user():
    messages = build_messages(ENTRY.question, ENTRY.ideal_answer, "a candidate answer")

    assert messages[0]["role"] == "system"
    assert "accuracy" in messages[0]["content"] and "groundedness" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert ENTRY.question in messages[1]["content"]
    assert ENTRY.ideal_answer in messages[1]["content"]
    assert "a candidate answer" in messages[1]["content"]


# ─────────────────────────────────────────────────────────────────────────────
# The real path — wire contract
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_real_judge_forces_the_submit_scores_tool_at_temperature_zero():
    payload = {"accuracy": 4, "groundedness": 4, "format": 4, "reasoning": "Matches the ideal."}
    api = FakeAsyncOpenAI(response=chat_completion(tool_arguments=json.dumps(payload)))

    score = await judge(ENTRY, "a candidate", client=api)

    sent = api.calls[0]
    assert sent["model"] == JUDGE_MODEL
    assert sent["temperature"] == 0
    assert sent["tools"] == [JUDGE_TOOL]
    assert sent["tool_choice"]["function"]["name"] == "submit_scores"
    assert isinstance(score, JudgeScore)
    assert score.reasoning == "Matches the ideal."


@pytest.mark.asyncio
async def test_real_judge_parses_all_four_fields():
    payload = {"accuracy": 2, "groundedness": 3, "format": 4, "reasoning": "Missing one detail."}
    api = FakeAsyncOpenAI(response=chat_completion(tool_arguments=json.dumps(payload)))

    score = await judge(ENTRY, "a candidate", client=api)

    assert (score.accuracy, score.groundedness, score.format) == (2, 3, 4)
