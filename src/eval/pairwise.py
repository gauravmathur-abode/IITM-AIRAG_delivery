"""Pairwise comparison judging — "which of these is better?" — and its biases.

This is the productionized output of `pairwise_demo.ipynb`.

Absolute scoring ("rate this 1-4", see `judge.py`) makes a judge anchor
inconsistently. Pairwise — "is A or B better?" — is a question judges answer
more reliably, because relative judgments are easier than absolute ones. The
source notebook's advice, worth repeating here: if a cohort adopts one eval
pattern, make it pairwise.

But pairwise carries biases, and this module encodes both the comparison
*and* the one mitigation that's cheap enough to always apply.

Position bias
    On a close call, a judge favors whichever answer it saw first. Ask the
    same pair twice, in both orders — if the winner flips, it isn't a real
    winner. `pairwise_consistent` is the fix: always flip and aggregate, and
    report a tie when the order matters. This is the one habit worth adopting
    unconditionally — it costs one extra call and prevents shipping a change
    that only "won" because of its slot.

Length bias
    A judge tends to read length as effort and prefer the longer answer even
    when it says nothing more. **Flipping position does NOT catch this** — a
    padded answer can win both orders and look like a "trustworthy" winner
    while being no better, only longer. Mitigating it needs a rubric that
    explicitly rewards conciseness, a strong judge, and spot-checks — there is
    no single trick that removes it. A stable winner from `pairwise_consistent`
    is necessary evidence of a real difference, not sufficient proof of one.

Self bias
    A judge tends to prefer answers written in its own model's style. If one
    model generates the answers and the same model judges them, the judge
    subtly favors its own output. Mitigate by judging with a model different
    from — and stronger than — whichever model(s) produced the candidates,
    the same reasoning `judge.py` gives for hard-coding `PAIRWISE_MODEL`
    rather than letting it default to an answer pipeline's model. This
    matters directly when comparing multiple pipelines: if one of them also
    answers with gpt-4o, it gets an unearned edge unless the judge is held
    fixed and independent of every pipeline under test.

No mitigation here eliminates a bias — each one bounds it. Stack them, and
still spot-check roughly 10% of comparisons by hand.
"""
from __future__ import annotations

import json
from typing import Any

from ._client import get_eval_client

#: Same "don't cut corners" rule as judge.py — never an answer pipeline's model.
PAIRWISE_MODEL = "gpt-4o"

PICK_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "pick",
        "description": "Pick which of the two answers better answers the question.",
        "parameters": {
            "type": "object",
            "properties": {"winner": {"type": "string", "enum": ["first", "second"]}},
            "required": ["winner"],
        },
    },
}

#: Fake-judge only. A "perceived quality" gap smaller than this is a coin-flip,
#: broken by position — this is what lets the offline demo reproduce position
#: bias on demand. The real (API) path has no equivalent knob; a real gpt-4o
#: judge exhibits these biases emergently, not on a threshold anyone set.
_FAKE_TIE_THRESHOLD = 0.2


def _perceived(text: str, must_mention: list[str]) -> float:
    """Fake-judge-only "perceived quality": true content plus a length bonus.

    The length bonus is a *deliberate simulation* of length bias, not a real
    quality signal — a real gpt-4o judge exhibits this bias emergently; this
    function fakes it on purpose so the lesson is reproducible without a key.
    """
    if not must_mention:
        return 3.0
    facts = sum(1 for m in must_mention if m.lower() in text.lower())
    quality = 3 * facts / len(must_mention)  # 0..3
    length_bonus = min(len(text.split()) / 50, 1.0) * 0.5  # 0..0.5 — SIMULATED length bias
    return quality + length_bonus


def _fake_pick(first_text: str, second_text: str, must_mention: list[str]) -> str:
    """Returns `'first'` or `'second'` — which POSITION the fake judge prefers.

    Simulates both length bias (the bonus inside `_perceived`) and position
    bias (ties go to whichever text was shown first).
    """
    qf = _perceived(first_text, must_mention)
    qs = _perceived(second_text, must_mention)
    if abs(qf - qs) < _FAKE_TIE_THRESHOLD:
        return "first"  # SIMULATED position bias: a close call defaults to the first slot
    return "first" if qf > qs else "second"


async def _real_pick(first_text: str, second_text: str, client: Any | None = None) -> str:
    """Ask gpt-4o which of two answers is better. Returns `'first'` or `'second'`."""
    client = client or get_eval_client()
    response = await client.chat.completions.create(
        model=PAIRWISE_MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": "Which answer better answers the question? Reply with the tool.",
            },
            {"role": "user", "content": f"FIRST:\n{first_text}\n\nSECOND:\n{second_text}"},
        ],
        tools=[PICK_TOOL],
        tool_choice={"type": "function", "function": {"name": "pick"}},
    )
    data = json.loads(response.choices[0].message.tool_calls[0].function.arguments)
    return data["winner"]


async def pairwise(
    first: tuple[str, str],
    second: tuple[str, str],
    *,
    must_mention: list[str] | None = None,
    use_fake: bool = False,
    client: Any | None = None,
) -> str:
    """One comparison. `first`/`second` are `(label, text)`; returns the winning LABEL.

    A single call is order-dependent by construction — that is the whole
    phenomenon this module exists to measure. Prefer
    :func:`pairwise_consistent` for anything you intend to trust; this
    function is exposed mainly so that one has something to call twice.

    Parameters
    ----------
    first, second:
        `(label, text)` pairs. The judge sees `first`, then `second`, in that order.
    must_mention:
        Required facts, used only by the fake path to compute simulated
        quality. Ignored by the real path — the real judge reads for meaning,
        not a checklist.
    use_fake:
        Route to the offline bias-simulating stand-in instead of calling the API.
    client:
        Inject an `AsyncOpenAI`-shaped client (tests use this).
    """
    if use_fake:
        pick = _fake_pick(first[1], second[1], must_mention or [])
    else:
        pick = await _real_pick(first[1], second[1], client=client)
    return first[0] if pick == "first" else second[0]


async def pairwise_consistent(
    x: tuple[str, str],
    y: tuple[str, str],
    *,
    must_mention: list[str] | None = None,
    use_fake: bool = False,
    client: Any | None = None,
) -> str:
    """Compare `x` and `y` in BOTH orders; only declare a winner if it wins both.

    This is the function worth calling in practice. If the winner depends on
    order, it is not a real winner: this returns `"TIE (order-dependent)"`
    rather than reporting whichever position bias happened to favor.

    Note the limit documented in the module docstring: this neutralizes
    *position* bias only. A verbose-but-not-better answer can still win
    consistently in both orders — a stable winner here is necessary evidence
    of a real difference, not sufficient proof of one.
    """
    w1 = await pairwise(x, y, must_mention=must_mention, use_fake=use_fake, client=client)
    w2 = await pairwise(y, x, must_mention=must_mention, use_fake=use_fake, client=client)
    if w1 == w2:
        return w1
    return "TIE (order-dependent)"
