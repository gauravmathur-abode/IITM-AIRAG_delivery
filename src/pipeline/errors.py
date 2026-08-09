"""Exception hierarchy for the pipeline package.

All pipeline-specific failures derive from :class:`PipelineError`, which lets
callers write one ``except PipelineError`` clause instead of enumerating types.

The distinction that matters most is *pre-flight* versus *in-flight*:

``BudgetExceededError`` (and its subclasses) are raised **before** any HTTP
request leaves the process — they are the token/cost guard rejecting a call.
They are deliberately **not** retryable: retrying the same oversized prompt
will fail identically, so :func:`~src.pipeline.pipeline.ask_llm_with_retry`
re-raises them immediately instead of burning three attempts and 3 seconds of
backoff on a certain failure.

``LLMCallError`` covers failures that happened while talking to the provider
and *are* worth retrying.
"""
from __future__ import annotations


class PipelineError(Exception):
    """Base class for every error raised by :mod:`src.pipeline`."""


# ─────────────────────────────────────────────────────────────────────────────
# Pre-flight guard failures — never retried
# ─────────────────────────────────────────────────────────────────────────────
class BudgetExceededError(PipelineError):
    """Base class for pre-call guard rejections (no API request was made)."""


class TokenLimitExceededError(BudgetExceededError):
    """Estimated prompt tokens exceeded ``Settings.max_prompt_tokens``.

    Parameters
    ----------
    estimated_tokens:
        The locally computed (tiktoken) prompt-token estimate.
    limit:
        The configured ceiling that was breached.
    model:
        Model the estimate was computed for — encodings are model-specific.
    """

    def __init__(self, estimated_tokens: int, limit: int, model: str) -> None:
        self.estimated_tokens = estimated_tokens
        self.limit = limit
        self.model = model
        super().__init__(
            f"prompt-token guard rejected the call: estimated {estimated_tokens} "
            f"tokens for model {model!r} exceeds the limit of {limit}"
        )


class CostLimitExceededError(BudgetExceededError):
    """Estimated worst-case cost exceeded ``Settings.max_estimated_cost_usd``.

    Parameters
    ----------
    estimated_cost_usd:
        Worst-case cost — estimated prompt tokens plus the *full* completion
        budget, since we cannot know in advance how much the model will write.
    limit_usd:
        The configured ceiling that was breached.
    model:
        Model the estimate was priced for.
    """

    def __init__(self, estimated_cost_usd: float, limit_usd: float, model: str) -> None:
        self.estimated_cost_usd = estimated_cost_usd
        self.limit_usd = limit_usd
        self.model = model
        super().__init__(
            f"cost guard rejected the call: estimated ${estimated_cost_usd:.6f} "
            f"for model {model!r} exceeds the limit of ${limit_usd:.6f}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# In-flight failures — retryable
# ─────────────────────────────────────────────────────────────────────────────
class LLMCallError(PipelineError):
    """The provider was reached but the call did not yield a usable answer.

    Raised for malformed tool-call payloads, refusals, and empty responses.
    Transport-level problems (timeouts, 5xx) surface as the OpenAI SDK's own
    exception types and are retried by the same wrapper.
    """


class StructuredOutputError(LLMCallError):
    """The model's structured (tool-call) payload was missing or unparseable."""
