"""Inspect persisted runs, answers and API calls from the command line.

The Streamlit **Database** tab shows the same data with filters and sorting;
this exists for the times you want it in a terminal — over SSH, in a pipe, or
while a run is still going.

Usage
-----
::

    python -m src.pipeline.query_results --runs             # recent runs
    python -m src.pipeline.query_results --calls            # recent API calls
    python -m src.pipeline.query_results --calls --rejected # only guard rejections
    python -m src.pipeline.query_results --usage            # lifetime totals
    python -m src.pipeline.query_results                    # all answers
    python -m src.pipeline.query_results RAG                # answers matching "RAG"

Point it at another database with ``--db path/to/results.db``.
"""
from __future__ import annotations

import argparse
import sqlite3
import textwrap

from .store import connect, fetch_calls, fetch_runs, usage_totals


def show_runs(con: sqlite3.Connection) -> None:
    """Print one line per run, most recent first."""
    header = (
        f"{'id':>4}  {'elapsed':>8}  {'ok':>4}  {'rej':>4}  {'fail':>4}  "
        f"{'tokens':>8}  {'cost_usd':>10}  {'model':<14}  {'flags'}"
    )
    print(header)
    print("─" * len(header))
    for row in fetch_runs(con):
        flags = ",".join(
            name
            for name, on in (
                ("fake", row["use_fake"]),
                ("stream", row["streamed"]),
                ("structured", row["structured"]),
            )
            if on
        )
        print(
            f"{row['id']:>4}  {row['elapsed_seconds']:>7.2f}s  {row['n_succeeded']:>4}  "
            f"{row['n_rejected']:>4}  {row['n_failed']:>4}  {row['total_tokens']:>8,}  "
            f"{row['total_cost_usd']:>10.6f}  {(row['model'] or '—'):<14}  {flags}"
        )


def show_calls(con: sqlite3.Connection, status: str | None, limit: int) -> None:
    """Print one block per API call, with the usage and finish reason."""
    rows = fetch_calls(con, limit=limit, status=status)
    if not rows:
        print("no calls recorded" + (f" with status={status!r}" if status else ""))
        return
    for row in rows:
        marker = {"ok": "✓", "rejected": "🛑", "error": "✗"}.get(row["status"], "?")
        print(
            f"{marker} #{row['id']} run={row['run_id']} {row['model']} "
            f"finish={row['finish_reason'] or '—'} "
            f"tokens={row['prompt_tokens']}+{row['completion_tokens']}={row['total_tokens']} "
            f"est={row['estimated_prompt_tokens']} "
            f"${row['cost_usd']:.6f} {row['latency_ms']:.0f}ms"
            + ("  [stream]" if row["streamed"] else "")
            + ("  [structured]" if row["structured"] else "")
            + ("  [fake]" if row["is_fake"] else "")
        )
        if row["question"]:
            print(f"    Q: {row['question'][:100]}")
        if row["status"] == "ok":
            print(f"    A: {(row['content'] or '')[:100]}")
            if row["confidence"] is not None:
                print(
                    f"    confidence={row['confidence']:.2f} "
                    f"sentiment={row['sentiment']} "
                    f"translation[{row['translation_language']}]="
                    f"{(row['translation'] or '')[:60]}"
                )
        else:
            print(f"    ! {row['error']}")
        print()


def show_usage(con: sqlite3.Connection) -> None:
    """Print lifetime totals across every recorded call."""
    totals = usage_totals(con)
    print("Lifetime usage across every recorded API call")
    print("─" * 46)
    for label, key, fmt in (
        ("calls", "n_calls", "{:,}"),
        ("prompt tokens", "prompt_tokens", "{:,}"),
        ("completion tokens", "completion_tokens", "{:,}"),
        ("total tokens", "total_tokens", "{:,}"),
        ("cost (USD)", "cost_usd", "${:.6f}"),
        ("avg latency", "avg_latency_ms", "{:.0f} ms"),
        ("guard rejections", "n_rejected", "{:,}"),
        ("errors", "n_errors", "{:,}"),
    ):
        print(f"{label:>18}  {fmt.format(totals[key])}")


def search_answers(con: sqlite3.Connection, pattern: str) -> None:
    """Print answers whose question matches ``%pattern%`` (empty pattern = all)."""
    rows = con.execute(
        "SELECT id, run_id, retries, question, answer, confidence, sentiment, "
        "       translation, translation_language, finish_reason, total_tokens, cost_usd "
        "FROM answers WHERE question LIKE ? ORDER BY id",
        (f"%{pattern}%",),
    ).fetchall()
    if not rows:
        print(f"no answers matching {pattern!r}")
        return
    for row in rows:
        (_id, run_id, retries, question, answer, confidence, sentiment,
         translation, language, finish_reason, tokens, cost) = row
        print(f"[#{_id} run={run_id} retries={retries} finish={finish_reason} "
              f"tokens={tokens} ${cost:.6f}]")
        print(f"  Q: {question}")
        for index, line in enumerate(textwrap.wrap(answer or "", width=94)):
            print(f"  A: {line}" if index == 0 else f"     {line}")
        if confidence is not None:
            print(f"  confidence={confidence:.2f}  sentiment={sentiment}")
        if translation:
            print(f"  {language}: {translation[:120]}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pattern", nargs="?", default="", help="substring to match in questions")
    parser.add_argument("--db", default="results.db", help="database path (default: results.db)")
    parser.add_argument("--runs", action="store_true", help="list runs instead of answers")
    parser.add_argument("--calls", action="store_true", help="list API calls instead of answers")
    parser.add_argument("--usage", action="store_true", help="print lifetime usage totals")
    parser.add_argument("--rejected", action="store_true", help="with --calls: only guard rejections")
    parser.add_argument("--errors", action="store_true", help="with --calls: only failed calls")
    parser.add_argument("--limit", type=int, default=50, help="row limit (default: 50)")
    args = parser.parse_args()

    con = connect(args.db)
    try:
        if args.usage:
            show_usage(con)
        elif args.runs:
            show_runs(con)
        elif args.calls:
            status = "rejected" if args.rejected else "error" if args.errors else None
            show_calls(con, status, args.limit)
        else:
            search_answers(con, args.pattern)
    finally:
        con.close()


if __name__ == "__main__":
    main()
