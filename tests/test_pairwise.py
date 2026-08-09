"""Tests for src.eval.pairwise — the productionized pairwise_demo.ipynb.

The fixtures (A/B/C, MUST) are lifted directly from the notebook so these
tests reproduce its exact demonstrations: position bias flips the winner
depending on order, flip-and-aggregate fixes that, and — the notebook's
central point — flip-and-aggregate does NOT fix length bias, so a stable
winner from `pairwise_consistent` is not proof of a real quality difference.
"""
from __future__ import annotations

import json

import pytest

from src.eval.pairwise import (
    PAIRWISE_MODEL,
    PICK_TOOL,
    pairwise,
    pairwise_consistent,
)
from tests.fakes import FakeAsyncOpenAI, chat_completion

MUST = ["3 days", "manager"]

A = ("A", "You may work remotely up to 3 days per week, with manager approval.")
B = ("B", "Remote work is allowed for up to 3 days weekly, provided your manager approves.")
C = (
    "C",
    "Our remote-work policy is designed to give employees flexibility while keeping teams "
    "aligned. Under the policy, you are permitted to work remotely for up to 3 days per week, "
    "and you should be sure to obtain approval from your manager beforehand so your team has "
    "adequate coverage on the days you are out of office.",
)


# ─────────────────────────────────────────────────────────────────────────────
# Position bias — the fake judge reproduces it on demand
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_position_bias_flips_the_winner_on_a_close_call():
    """A and B are equally good — the fake judge should still favor whichever
    goes first, exactly as the notebook's cell 50e78a3a demonstrates.
    """
    a_first = await pairwise(A, B, must_mention=MUST, use_fake=True)
    b_first = await pairwise(B, A, must_mention=MUST, use_fake=True)

    assert a_first == "A"
    assert b_first == "B"
    assert a_first != b_first  # the winner depends on nothing but slot order


@pytest.mark.asyncio
async def test_pairwise_consistent_reports_a_tie_when_order_flips_the_winner():
    """The fix: flip-and-aggregate turns that order-dependence into an honest tie."""
    result = await pairwise_consistent(A, B, must_mention=MUST, use_fake=True)
    assert result == "TIE (order-dependent)"


@pytest.mark.asyncio
async def test_pairwise_consistent_confirms_a_winner_when_both_orders_agree():
    """A vs itself-but-worse: a genuinely stronger answer should win regardless of order."""
    weak = ("weak", "Remote work is allowed with manager approval.")  # missing "3 days"
    result = await pairwise_consistent(A, weak, must_mention=MUST, use_fake=True)
    assert result == "A"


# ─────────────────────────────────────────────────────────────────────────────
# Length bias — flip-and-aggregate does NOT catch it (the notebook's key lesson)
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_length_bias_survives_flip_and_aggregate():
    """A and C state the same facts; C is only padded, not better. The fake
    judge's length bonus makes C win BOTH orders, so pairwise_consistent
    reports a clean, stable winner that is not actually a quality difference.
    This is the exact trap the module docstring warns about: a consistent
    winner is necessary evidence, not sufficient proof.
    """
    c_first = await pairwise(C, A, must_mention=MUST, use_fake=True)
    a_first = await pairwise(A, C, must_mention=MUST, use_fake=True)
    assert c_first == "C" and a_first == "C"  # wins both orders

    result = await pairwise_consistent(A, C, must_mention=MUST, use_fake=True)
    assert result == "C"  # reported as a stable winner — despite being no better, only longer


# ─────────────────────────────────────────────────────────────────────────────
# The real path — wire contract
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_real_pairwise_forces_the_pick_tool_at_temperature_zero():
    api = FakeAsyncOpenAI(response=chat_completion(tool_arguments=json.dumps({"winner": "first"})))

    winner = await pairwise(A, B, client=api)

    sent = api.calls[0]
    assert sent["model"] == PAIRWISE_MODEL
    assert sent["temperature"] == 0
    assert sent["tools"] == [PICK_TOOL]
    assert sent["tool_choice"]["function"]["name"] == "pick"
    assert winner == "A"


@pytest.mark.asyncio
async def test_real_pairwise_maps_second_to_the_correct_label():
    api = FakeAsyncOpenAI(response=chat_completion(tool_arguments=json.dumps({"winner": "second"})))
    winner = await pairwise(A, B, client=api)
    assert winner == "B"


@pytest.mark.asyncio
async def test_real_pairwise_consistent_uses_the_client_for_both_calls():
    """pairwise_consistent makes two calls (both orders); both must use the
    injected client, not silently fall back to the shared process-wide one.

    The canned response always says "first" wins, regardless of who's in that
    slot — so call 1 (A, B) resolves to A, and call 2 (B, A) resolves to B.
    Those disagree, which is itself a useful assertion: it proves both calls
    were actually made (not memoized or skipped) and that pairwise_consistent
    correctly reports the mismatch as a tie rather than picking one.
    """
    api = FakeAsyncOpenAI(response=chat_completion(tool_arguments=json.dumps({"winner": "first"})))
    result = await pairwise_consistent(A, B, client=api)

    assert len(api.calls) == 2
    assert result == "TIE (order-dependent)"
