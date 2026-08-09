"""Evaluation subsystem — the offline ground truth (`golden`) and, from Week 6, the judge.

Separate from `src.pipeline` on purpose: the pipeline answers questions, this
package grades those answers. Neither needs to import the other's internals —
`golden.py` depends only on Pydantic, so a golden set can be loaded and
validated without ever constructing an LLM client.
"""
from __future__ import annotations

from .golden import GoldenEntry, GoldenSetError, load_golden
from .judge import JudgeScore, judge
from .pairwise import pairwise, pairwise_consistent

__all__ = [
    "GoldenEntry",
    "GoldenSetError",
    "JudgeScore",
    "judge",
    "load_golden",
    "pairwise",
    "pairwise_consistent",
]
