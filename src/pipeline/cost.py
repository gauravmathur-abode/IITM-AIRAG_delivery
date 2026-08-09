"""Token pricing — turn a usage block into dollars.

``RATES`` maps a model name to ``(input_rate, output_rate)`` in **USD per
1,000,000 tokens**.

.. warning::
   These rates are representative and go stale. **Verify against today's
   published pricing** before quoting a cost figure to anyone. The formula is
   exact; the constants are the part that rots.

Two consumers:

* :func:`compute_cost_usd` prices a *completed* call from ``response.usage`` —
  the billing truth.
* :func:`estimate_cost_usd` prices a call *before* it is made, using a local
  token estimate and the full completion budget. It is deliberately pessimistic:
  the guard should refuse a call that *might* be expensive, not only one that
  turns out to be.
"""
from __future__ import annotations

# $ per 1,000,000 tokens — (input_rate, output_rate). VERIFY AGAINST TODAY'S PRICING.
RATES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
}


def compute_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Price a completed call: ``(in * in_rate + out * out_rate) / 1e6``.

    Returns ``0.0`` for an unknown model. ``Settings`` rejects unpriced models at
    construction time, so a zero here means the caller bypassed ``Settings`` —
    not that the call was free.
    """
    if model not in RATES:
        return 0.0
    in_rate, out_rate = RATES[model]
    return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000


def estimate_cost_usd(model: str, prompt_tokens: int, max_completion_tokens: int) -> float:
    """Worst-case price for a call not yet made.

    Assumes the model writes its entire completion budget. Real cost is almost
    always lower — that is the point. An estimate that could undershoot would let
    the exact calls the guard exists to stop slip through.
    """
    return compute_cost_usd(model, prompt_tokens, max_completion_tokens)
