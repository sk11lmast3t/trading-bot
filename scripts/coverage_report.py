"""CLI for read-only symbol coverage / thin-history reporting.

    python scripts/coverage_report.py --data data_kucoin \
        --expect-symbols RIVER/USDT EDEN/USDT JELLYJELLY/USDT POWER/USDT GRAM/USDT USELESS/USDT \
        --out reports/coverage_report.md --csv reports/coverage_report.csv

Writes only the optional --out / --csv paths and refuses to overwrite existing
files. Never reads network data or production state.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.data_coverage import (  # noqa: E402
    DEFAULT_MIN_COVERAGE, DEFAULT_REQUIRED_MONTHS, render_csv, render_markdown, scan_data_dir,
)


def _write_new(path: str, text: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(text)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default="data_kucoin", help="directory containing *_5m.csv files")
    parser.add_argument("--expect-symbols", nargs="*", default=[],
                        help="symbols expected to exist; absent ones are reported as missing")
    parser.add_argument("--required-months", type=int, default=DEFAULT_REQUIRED_MONTHS)
    parser.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE)
    parser.add_argument("--base-step", default="5min")
    parser.add_argument("--out", help="write Markdown report here (refuses to overwrite)")
    parser.add_argument("--csv", help="write CSV table here (refuses to overwrite)")
    args = parser.parse_args(argv)
    if args.required_months < 1:
        parser.error("--required-months must be >= 1")
    if not (0.0 < args.min_coverage <= 1.0):
        parser.error("--min-coverage must be in (0, 1]")
    for path in (args.out, args.csv):
        if path and os.path.exists(path):
            raise SystemExit(f"Refusing to overwrite existing file: {path}")
    try:
        entries = scan_data_dir(args.data, expected_symbols=args.expect_symbols,
                                required_months=args.required_months,
                                min_coverage=args.min_coverage, base_step=args.base_step)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    markdown = render_markdown(entries, data_dir=args.data, required_months=args.required_months,
                               min_coverage=args.min_coverage)
    print(markdown)
    if args.out:
        _write_new(args.out, markdown + "\n")
        print(f"Markdown written to {args.out}")
    if args.csv:
        _write_new(args.csv, render_csv(entries))
        print(f"CSV written to {args.csv}")
    # Render diagnostics while signalling invalid input to automated callers.
    return 2 if any(e.status.startswith("invalid_") for e in entries) else 0


if __name__ == "__main__":
    raise SystemExit(main())
