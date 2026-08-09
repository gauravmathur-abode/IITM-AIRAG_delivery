"""Pre-call budget guard — estimate locally, then decide whether to call at all.

The rule this module enforces: **no request leaves the process until we have
counted what it will cost.** Two ceilings, both from ``Settings``:

* ``max_prompt_tokens`` — a size limit. Catches a prompt that has grown without
  anyone noticing (a whole document pasted into a question, a runaway retrieval
  context in Week 8).
* ``max_estimated_cost_usd`` — a money limit. Catches the case where the prompt
  is a reasonable size but the model is expensive.

Both are checked before the API call. A rejection raises a
:class:`~src.pipeline.errors.BudgetExceededError` subclass, which the retry
wrapper treats as terminal: the same prompt will breach the same ceiling on
attempt two, so retrying only wastes wall-clock time.

Estimating versus measuring
---------------------------
tiktoken counts the *prompt* exactly, offline and for free. Two things it cannot
know:

1. **The completion length.** We assume the worst case — the full
   ``max_completion_tokens`` budget. A guard that assumed the average would let
   through the expensive calls it exists to stop.
2. **Per-message overhead.** The API adds a few tokens per message for role
   framing, and tool schemas are themselves billed as input. Both are counted
   here (see :func:`estimate_prompt_tokens`), so the estimate lands slightly
   *above* the provider's ``usage.prompt_tokens`` rather than below it.

Every ``LLMCallRecord`` keeps the estimate alongside the real usage, so the
accuracy of this module can be audited from the logs rather than assumed.
"""
from __future__ import annotations

import functools
import json
from typing import Any, Iterable

from .cost import estimate_cost_usd
from .errors import CostLimitExceededError, TokenLimitExceededError
from .logging_config import get_logger
from .models import TokenEstimate
from .settings import Settings

log = get_logger()

#: Tokens the API adds per message for role/framing metadata. The published
#: chat-format overhead for the gpt-4o family; small, but counted so the
#: estimate errs high.
_TOKENS_PER_MESSAGE = 4

#: Tokens added once per request for the assistant's reply priming.
_TOKENS_PER_REPLY = 3

#: Characters per token when tiktoken is unavailable. The usual English rule of
#: thumb; ``TokenEstimate.exact`` is set False so callers know it was used.
_FALLBACK_CHARS_PER_TOKEN = 4


@functools.lru_cache(maxsize=8)
def _encoding_for(model: str):
    """Return a cached tiktoken encoding, or ``None`` if unavailable.

    Cached because ``encoding_for_model`` reads (and on first use downloads) an
    encoding file — doing that per call would dominate the latency of the guard
    it is supposed to make cheap. ``None`` propagates the fallback path rather
    than raising: a missing encoding should degrade the estimate, never block a
    run.
    """
    try:
        import tiktoken

        return tiktoken.encoding_for_model(model)
    except KeyError:
        # Model unknown to tiktoken (newer than the installed version).
        # cl100k_base is the right family default for GPT-4-class models.
        try:
            import tiktoken

            return tiktoken.get_encoding("cl100k_base")
        except Exception:  # pragma: no cover - tiktoken missing entirely
            return None
    except Exception:  # pragma: no cover - tiktoken not installed
        return None


def count_tokens(text: str, model: str = "gpt-4o-mini") -> tuple[int, bool]:
    """Count tokens in ``text``.

    Returns
    -------
    tuple[int, bool]
        ``(token_count, exact)``. ``exact`` is False when the chars/4 heuristic
        was used because tiktoken could not be loaded.
    """
    enc = _encoding_for(model)
    if enc is None:
        return max(1, len(text) // _FALLBACK_CHARS_PER_TOKEN), False
    return len(enc.encode(text)), True


def estimate_prompt_tokens(
    messages: Iterable[dict[str, Any]],
    model: str = "gpt-4o-mini",
    tools: list[dict[str, Any]] | None = None,
) -> tuple[int, bool]:
    """Estimate the billed prompt tokens for a full request.

    Counts three things the provider bills as input:

    * the text of every message,
    * per-message role/framing overhead,
    * the serialised tool schema, when tools are attached — a forgotten cost
      that can exceed a short question.

    Parameters
    ----------
    messages:
        The ``messages`` list exactly as it will be sent.
    model:
        Model name, used to select the encoding.
    tools:
        Tool definitions that will accompany the request, if any.

    Returns
    -------
    tuple[int, bool]
        ``(estimated_tokens, exact)``.
    """
    total = _TOKENS_PER_REPLY
    exact = True

    for message in messages:
        total += _TOKENS_PER_MESSAGE
        for value in message.values():
            if isinstance(value, str):
                n, ok = count_tokens(value, model)
                total += n
                exact = exact and ok

    if tools:
        # The schema is sent verbatim as JSON and billed as input.
        n, ok = count_tokens(json.dumps(tools), model)
        total += n
        exact = exact and ok

    return total, exact


def check_budget(
    messages: list[dict[str, Any]],
    settings: Settings,
    tools: list[dict[str, Any]] | None = None,
) -> TokenEstimate:
    """Estimate the call, and raise if it breaches a configured ceiling.

    Always returns an estimate — including when ``enable_token_guard`` is False,
    in which case the ceilings are not enforced but the numbers are still
    recorded so the logs stay comparable across both modes.

    Parameters
    ----------
    messages:
        The request's ``messages`` list.
    settings:
        Configuration supplying the model, ceilings and the guard switch.
    tools:
        Tool definitions accompanying the request, if any.

    Returns
    -------
    TokenEstimate
        The pre-call estimate, to be attached to the resulting call record.

    Raises
    ------
    TokenLimitExceededError
        Estimated prompt tokens exceed ``settings.max_prompt_tokens``.
    CostLimitExceededError
        Worst-case cost exceeds ``settings.max_estimated_cost_usd``.
    """
    prompt_tokens, exact = estimate_prompt_tokens(messages, settings.model, tools)
    cost = estimate_cost_usd(settings.model, prompt_tokens, settings.max_completion_tokens)

    estimate = TokenEstimate(
        prompt_tokens=prompt_tokens,
        max_completion_tokens=settings.max_completion_tokens,
        estimated_cost_usd=cost,
        exact=exact,
    )

    if not settings.enable_token_guard:
        log.info(
            "budget_estimate_unenforced",
            extra={
                "data": {
                    "event": "budget_estimate",
                    "enforced": False,
                    **estimate.model_dump(mode="json"),
                }
            },
        )
        return estimate

    base = {
        "event": "budget_rejected",
        "model": settings.model,
        **estimate.model_dump(mode="json"),
    }

    if prompt_tokens > settings.max_prompt_tokens:
        log.warning(
            "budget_rejected_tokens",
            extra={"data": {**base, "reason": "prompt_tokens", "limit": settings.max_prompt_tokens}},
        )
        raise TokenLimitExceededError(prompt_tokens, settings.max_prompt_tokens, settings.model)

    if cost > settings.max_estimated_cost_usd:
        log.warning(
            "budget_rejected_cost",
            extra={
                "data": {
                    **base,
                    "reason": "estimated_cost_usd",
                    "limit": settings.max_estimated_cost_usd,
                }
            },
        )
        raise CostLimitExceededError(cost, settings.max_estimated_cost_usd, settings.model)

    log.info(
        "budget_ok",
        extra={
            "data": {
                "event": "budget_ok",
                "enforced": True,
                "model": settings.model,
                **estimate.model_dump(mode="json"),
            }
        },
    )
    return estimate
