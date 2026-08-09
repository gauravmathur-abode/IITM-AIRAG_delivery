"""Lazily-built shared AsyncOpenAI client for the eval subsystem.

Deliberately separate from `src.pipeline.llm_client`'s client: that one is
tied to `Settings` (model, temperature, timeout — all answer-pipeline
concerns). The judge and pairwise comparator use a hard-coded strong model and
a fixed `temperature=0`, so they need no configuration at all — just a pooled
connection, built once per process the same way `llm_client.get_client` does.
"""
from __future__ import annotations

from typing import Any

_client: Any | None = None


def get_eval_client() -> Any:
    """Return the process-wide AsyncOpenAI client for judging, building it lazily.

    Deferred so importing `judge.py`/`pairwise.py` — which the fake path and
    the tests both do — never requires an API key or a network stack.
    """
    global _client
    if _client is None:
        from dotenv import load_dotenv
        from openai import AsyncOpenAI

        load_dotenv()
        _client = AsyncOpenAI()
    return _client


def reset_eval_client() -> None:
    """Drop the shared client. For tests, and for switching API credentials."""
    global _client
    _client = None
