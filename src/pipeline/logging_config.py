"""JSON-formatted logging for the pipeline package.

Every module in src/pipeline/ uses this same logger via:
    from .logging_config import get_logger
    log = get_logger()

Week 5 update
-------------
JsonFormatter now merges an optional ``data`` dict from the log record's
``extra`` kwarg into the emitted JSON object.  This lets callers attach
arbitrary structured fields without resorting to string formatting:

    log.info("llm_call_ok", extra={"data": {"event": "llm_call", "tokens": 42}})
    # → {"ts": ..., "level": "INFO", "msg": "llm_call_ok", "event": "llm_call", "tokens": 42}
"""
from __future__ import annotations
import json
import logging
import time
from pathlib import Path


class JsonFormatter(logging.Formatter):
    """Emit one JSON record per log line — machine-readable, grep-friendly.

    If the log record carries a ``data`` dict (passed via ``extra={"data": {...}}``),
    its key-value pairs are merged into the top-level JSON object so they are
    directly queryable without nested parsing.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts":     round(time.time(), 3),
            "level":  record.levelname,
            "msg":    record.getMessage(),
            "logger": record.name,
        }
        # Merge structured extras when callers pass extra={"data": {...}}
        if hasattr(record, "data") and isinstance(record.data, dict):
            payload.update(record.data)
        return json.dumps(payload)


def get_logger(
    name: str = "pipeline",
    log_path: str | Path = "logs/pipeline.log",
) -> logging.Logger:
    """Return a configured logger that writes JSON lines to a file.

    Safe to call multiple times — won't double-attach handlers.
    """
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)

    if log.handlers:              # already configured — don't double-attach
        return log

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_path)
    fh.setFormatter(JsonFormatter())
    log.addHandler(fh)

    # Also echo to stdout so developers see events without tailing the log file
    sh = logging.StreamHandler()
    sh.setFormatter(JsonFormatter())
    log.addHandler(sh)

    return log
