"""Print a read-only daily or weekly report from the paper review database."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core import state
from core.trade_review_report import load_jobs_readonly, render_markdown, summarize_jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", choices=("daily", "weekly"), default="daily")
    parser.add_argument("--database", help="SQLite database path (defaults to paper state DB)")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)
    database = args.database or state.DB_PATH
    result = summarize_jobs(load_jobs_readonly(database), period=args.period)
    print(json.dumps(result, indent=2, sort_keys=True) if args.json else render_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
