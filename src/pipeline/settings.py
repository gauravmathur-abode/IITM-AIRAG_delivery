"""Typed configuration + run summary — Pydantic v2 models.

Two models with different roles:

``Settings``
    Configuration. Same for every call in a run, validated at construction time
    so a bad value fails loudly at startup rather than three batches in.

``RunSummary``
    Observation. One row per execution, produced at run end.

The four Week 5 switches
------------------------
Each feature the assignment asks for is gated by a field on ``Settings`` and
nothing else — no environment sniffing inside the call path, no hidden globals.
That is what lets the Streamlit sidebar flip any of them per request:

===========================  ==========================================================
``enable_streaming``         Call the API with ``stream=True`` and collect usage via
                             ``stream_options={"include_usage": True}``. The returned
                             ``Answer`` is identical either way — streaming changes
                             *when* text arrives, not *what* arrives.
``enable_token_guard``       Estimate prompt tokens (and worst-case cost) locally
                             with tiktoken **before** the request leaves the process,
                             and reject the call if either ceiling is breached.
``use_structured_output``    Force the model to fill a declared schema —
                             content · confidence · sources · sentiment · translation
                             — via tool-calling. When off, a plain-text call is made
                             and only ``content`` is populated.
``use_fake``                 Swap the whole provider for the offline stand-in in
                             :mod:`src.pipeline.fake_llm`. No key, no network, no cost.
===========================  ==========================================================

Environment overrides
---------------------
:func:`load_settings` reads ``KA_``-prefixed environment variables so a run can
be reconfigured without editing code::

    KA_MODEL=gpt-4o KA_ENABLE_STREAMING=true python -m src.pipeline.pipeline

``OPENAI_API_KEY`` is deliberately *not* a ``Settings`` field. Secrets belong in
the environment (loaded from ``.env`` by python-dotenv) where they cannot be
serialised into a log line, a results file or a database row by accident.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from .cost import RATES

# Strings accepted as boolean true in ``KA_*`` environment variables.
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


class Settings(BaseModel):
    """Runtime configuration. Validated at construction time."""

    model_config = {"validate_assignment": True}

    # ── I/O paths ─────────────────────────────────────────────────────────────
    questions_csv: Path = Path("data/questions.csv")
    results_json: Path = Path("results.json")
    results_db: Path = Path("results.db")
    log_path: Path = Path("logs/pipeline.log")

    # ── Pipeline knobs ────────────────────────────────────────────────────────
    batch_size: int = Field(5, gt=0, le=20, description="Questions fired concurrently per batch.")
    fail_rate: float = Field(
        0.0, ge=0.0, le=1.0, description="Injected failure rate — fake path only, for retry demos."
    )
    max_retries: int = Field(3, ge=1, le=10, description="Attempts per question before giving up.")
    model: str = "gpt-4o-mini"
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    max_completion_tokens: int = Field(
        800, gt=0, description="Hard cap on output tokens; also the guard's worst-case assumption."
    )
    request_timeout_s: float = Field(60.0, gt=0.0, description="Per-request timeout in seconds.")
    use_fake: bool = Field(
        False, description="True routes every call to the offline fake LLM (no key, no cost)."
    )

    # ── SWITCH 1: streaming ───────────────────────────────────────────────────
    enable_streaming: bool = Field(
        False,
        description=(
            "Call the API with stream=True. Usage is still captured via "
            "stream_options={'include_usage': True}, so observability is identical "
            "to the non-streaming path."
        ),
    )

    # ── SWITCH 2: pre-call token / cost guard ─────────────────────────────────
    enable_token_guard: bool = Field(
        True,
        description=(
            "Estimate prompt tokens and worst-case cost with tiktoken BEFORE calling, "
            "and reject the call if a ceiling is exceeded."
        ),
    )
    max_prompt_tokens: int = Field(
        2000, gt=0, description="Prompt-token ceiling enforced when enable_token_guard=True."
    )
    max_estimated_cost_usd: float = Field(
        0.05,
        gt=0.0,
        description=(
            "Worst-case per-call cost ceiling in USD, enforced when enable_token_guard=True. "
            "Worst case = estimated prompt tokens + the full max_completion_tokens budget."
        ),
    )

    # ── SWITCH 3: structured output ───────────────────────────────────────────
    use_structured_output: bool = Field(
        True,
        description=(
            "Force the model to fill the answer schema: content, confidence, sources, "
            "sentiment and translation. When False, a plain-text call is made and only "
            "content is populated."
        ),
    )
    translation_language: str = Field(
        "Spanish", min_length=1, description="Target language for the `translation` field."
    )
    require_sources: bool = Field(
        False,
        description=(
            "Add `sources` to the schema's required list. Off by default: without a "
            "retrieval corpus (Week 8) a model asked for mandatory citations invents them."
        ),
    )

    # ── Validators ────────────────────────────────────────────────────────────
    @field_validator("model")
    @classmethod
    def _model_must_be_priced(cls, v: str) -> str:
        """Reject models we have no pricing for.

        Cost tracking and the cost guard are both meaningless without a rate, and
        a silent 0.0 cost is worse than a startup error — it looks like the run
        was free.
        """
        if v not in RATES:
            known = ", ".join(sorted(RATES))
            raise ValueError(f"no pricing configured for model {v!r}; known models: {known}")
        return v

    @model_validator(mode="after")
    def _guard_budget_must_admit_one_call(self) -> "Settings":
        """Ensure the cost ceiling can actually admit an empty prompt.

        If ``max_estimated_cost_usd`` is below the cost of ``max_completion_tokens``
        alone, the guard rejects *every* call including a one-word prompt. That is
        a misconfiguration, not a policy, so we catch it at construction.
        """
        if not self.enable_token_guard:
            return self
        _, out_rate = RATES[self.model]
        floor = self.max_completion_tokens * out_rate / 1_000_000
        if self.max_estimated_cost_usd < floor:
            raise ValueError(
                f"max_estimated_cost_usd=${self.max_estimated_cost_usd:.6f} is below the "
                f"${floor:.6f} output-only floor for max_completion_tokens="
                f"{self.max_completion_tokens} on {self.model}: every call would be rejected. "
                f"Raise the cost ceiling or lower max_completion_tokens."
            )
        return self


class RunSummary(BaseModel):
    """One row per pipeline execution. Persisted to the ``runs`` table."""

    started_at: float
    elapsed_seconds: float = Field(ge=0.0)
    n_questions: int = Field(ge=0)
    n_succeeded: int = Field(ge=0)
    n_failed: int = Field(default=0, ge=0)
    n_rejected: int = Field(
        default=0, ge=0, description="Questions the pre-call guard refused to send."
    )
    n_retries_total: int = Field(ge=0)
    total_cost_usd: float = Field(ge=0.0)
    total_prompt_tokens: int = Field(default=0, ge=0)
    total_completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    fail_rate: float = Field(ge=0.0, le=1.0)
    use_fake: bool
    model: str = ""
    streamed: bool = False
    structured: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Environment loading
# ─────────────────────────────────────────────────────────────────────────────
def _coerce(raw: str, field_name: str, annotation: Any) -> Any:
    """Convert one ``KA_*`` string into the type its ``Settings`` field expects."""
    if annotation is bool:
        lowered = raw.strip().lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        raise ValueError(
            f"KA_{field_name.upper()}={raw!r} is not a boolean; "
            f"use one of {sorted(_TRUE | _FALSE)}"
        )
    if annotation is int:
        return int(raw)
    if annotation is float:
        return float(raw)
    if annotation is Path:
        return Path(raw)
    return raw


def load_settings(**overrides: Any) -> Settings:
    """Build ``Settings`` from defaults, then ``KA_*`` env vars, then ``overrides``.

    Precedence runs left to right, so an explicit keyword argument always wins —
    that is how the Streamlit sidebar overrides a deployed configuration for a
    single request without mutating any shared state.

    Examples
    --------
    >>> import os; os.environ["KA_ENABLE_STREAMING"] = "true"
    >>> load_settings().enable_streaming
    True
    >>> load_settings(enable_streaming=False).enable_streaming
    False
    """
    values: dict[str, Any] = {}
    for name, field in Settings.model_fields.items():
        raw = os.getenv(f"KA_{name.upper()}")
        if raw is not None:
            values[name] = _coerce(raw, name, field.annotation)
    values.update(overrides)
    return Settings(**values)
