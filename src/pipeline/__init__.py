"""Knowledge Assistant pipeline — the application track.

Import surface for callers outside the package (``api/main.py``, ``ui/app.py``,
the tests). Re-exported here so consumers depend on the package rather than on
which module a name currently lives in — the Week 5 refactor moved several, and
this is the seam that absorbs the next such move.

Module map
----------
``settings``        typed configuration; every feature switch
``models``          Question · Answer · LLMCallRecord
``errors``          exception hierarchy: retryable vs terminal
``cost``            token pricing
``schemas``         the structured-output tool schema
``token_guard``     pre-call estimation and the budget ceilings
``llm_client``      real OpenAI calls
``fake_llm``        offline stand-in with the identical contract
``recorder``        persists every call
``pipeline``        batching, retry, run summary
``store``           SQLite persistence and migration
``logging_config``  the JSON logger
"""
from __future__ import annotations

from .errors import (
    BudgetExceededError,
    CostLimitExceededError,
    LLMCallError,
    PipelineError,
    StructuredOutputError,
    TokenLimitExceededError,
)
from .models import Answer, LLMCallRecord, Question, TokenEstimate
from .settings import RunSummary, Settings, load_settings

__all__ = [
    "Answer",
    "BudgetExceededError",
    "CostLimitExceededError",
    "LLMCallError",
    "LLMCallRecord",
    "PipelineError",
    "Question",
    "RunSummary",
    "Settings",
    "StructuredOutputError",
    "TokenEstimate",
    "TokenLimitExceededError",
    "load_settings",
]
