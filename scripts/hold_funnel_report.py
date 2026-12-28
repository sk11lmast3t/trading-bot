"""CLI for offline HOLD/skip funnel diagnostics from decisions.csv.

    python scripts/hold_funnel_report.py --decisions logs/decisions.csv \
        --out reports/hold_funnel_run.md --csv reports/hold_funnel_run.csv

Read-only on the decisions log; writes only new --out/--csv files and refuses
to overwrite existing files.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.hold_diagnostics import (  # noqa: E402
    analyze_decisions, read_decisions_csv, render_csv, render_markdown,
)


def _write_new(path: str, text: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(text)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--decisions", default="logs/decisions.csv",
                        help="decision CSV path (read-only)")
    parser.add_argument("--out", help="write Markdown report here (refuses overwrite)")
    parser.add_argument("--csv", help="write long-form CSV summary here (refuses overwrite)")
    parser.add_argument("--top", type=int, default=20, help="top exact reasons listed (default 20)")
    args = parser.parse_args(argv)
    if args.top < 1:
        parser.error("--top must be at least 1")
    for path in (args.out, args.csv):
        if path and os.path.exists(path):
            raise SystemExit(f"Refusing to overwrite existing file: {path}")
    if not os.path.isfile(args.decisions):
        print(f"Decision log not found: {args.decisions}", file=sys.stderr)
        return 2
    rows = read_decisions_csv(args.decisions)
    summary = analyze_decisions(rows, top_n=args.top)
    markdown = render_markdown(summary, source=args.decisions)
    print(markdown)
    if args.out:
        _write_new(args.out, markdown + "\n")
        print(f"Markdown written to {args.out}")
    if args.csv:
        _write_new(args.csv, render_csv(summary))
        print(f"CSV written to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
