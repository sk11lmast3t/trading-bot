"""Read-only daily/weekly summaries of persisted post-trade review jobs.

Model-generated factors are counted as repeated wording only. This module does
not infer causality, evaluate strategy quality, or call a model.
"""
from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from urllib.parse import quote


def _as_utc(value):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _period_bounds(period, today=None):
    if period not in {"daily", "weekly"}:
        raise ValueError("period must be daily or weekly")
    today = today or datetime.now(timezone.utc).date()
    if isinstance(today, datetime):
        today = today.date()
    elif isinstance(today, str):
        today = date.fromisoformat(today)
    if not isinstance(today, date):
        raise ValueError("today must be a date or ISO date string")
    if period == "daily":
        start_day = today
    else:
        start_day = today - timedelta(days=today.weekday())
    start = datetime.combine(start_day, time.min, tzinfo=timezone.utc)
    return start, start + timedelta(days=1 if period == "daily" else 7)


def summarize_jobs(jobs, *, period="daily", today=None):
    """Return deterministic counts over jobs created in the UTC period."""
    start, end = _period_bounds(period, today)
    selected = []
    for job in jobs:
        created = _as_utc(job.get("created_at"))
        if created is not None and start <= created < end:
            selected.append(job)

    statuses = Counter(str(job.get("status") or "unknown") for job in selected)
    factors, unknowns = Counter(), Counter()
    outcome_counts = Counter()
    completed, malformed = 0, 0
    for job in selected:
        if job.get("status") != "completed":
            continue
        try:
            report = json.loads(job.get("report_json") or "")
            facts = report.get("observed_facts") if isinstance(report, dict) else None
            if not isinstance(facts, dict):
                raise ValueError("invalid report shape")
            completed += 1
            pnl = facts.get("net_pnl")
            if isinstance(pnl, (int, float)) and not isinstance(pnl, bool):
                outcome_counts["positive" if pnl > 0 else "negative" if pnl < 0 else "flat"] += 1
            for field, counter in (("possible_factors", factors), ("unknowns", unknowns)):
                values = report.get(field, [])
                if isinstance(values, list):
                    counter.update(item.strip() for item in values
                                   if isinstance(item, str) and item.strip())
        except (ValueError, TypeError, json.JSONDecodeError):
            malformed += 1

    return {
        "period": period,
        "start_utc": start.isoformat(),
        "end_utc_exclusive": end.isoformat(),
        "jobs_created": len(selected),
        "statuses": dict(sorted(statuses.items())),
        "completed_reports_read": completed,
        "malformed_completed_reports": malformed,
        "outcome_counts_from_recorded_net_pnl": dict(sorted(outcome_counts.items())),
        "repeated_hypothesis_wording": factors.most_common(10),
        "repeated_unknown_wording": unknowns.most_common(10),
        "limitations": [
            "This summarizes review jobs created in the UTC period and their current statuses.",
            "LLM factors are hypotheses from recorded fields; repetition is not causality or validation.",
            "Outcomes are counts only and do not establish strategy performance or profitability.",
            "Malformed completed reports are counted and excluded from factor/outcome summaries.",
        ],
    }


def load_jobs_readonly(database):
    """Read saved jobs without SQLite schema initialization or write access."""
    absolute = str(Path(database).expanduser().resolve()).replace(os.sep, "/")
    uri = "file:" + quote(absolute, safe="/:\\") + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT trade_id,status,report_json,created_at FROM trade_review_jobs "
            "ORDER BY created_at,trade_id"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def render_markdown(summary):
    lines = [
        f"# Paper trade review — {summary['period']}", "",
        f"UTC window: `{summary['start_utc']}` to `{summary['end_utc_exclusive']}` (end exclusive).",
        f"Jobs created: **{summary['jobs_created']}**; completed reports read: **{summary['completed_reports_read']}**; "
        f"malformed completed reports: **{summary['malformed_completed_reports']}**.", "",
        "## Current job statuses", "",
    ]
    if summary["statuses"]:
        lines.extend(f"- `{key}`: {value}" for key, value in summary["statuses"].items())
    else:
        lines.append("- No review jobs were created in this period.")
    lines.extend(["", "## Recorded net PnL outcome counts", ""])
    outcomes = summary["outcome_counts_from_recorded_net_pnl"]
    lines.extend([f"- `{key}`: {value}" for key, value in outcomes.items()] or ["- No completed review with recorded net PnL."])
    for title, key in (("Repeated hypothesis wording", "repeated_hypothesis_wording"),
                       ("Repeated unknown wording", "repeated_unknown_wording")):
        lines.extend(["", f"## {title}", ""])
        rows = summary[key]
        lines.extend(f"- ({count}) {text}" for text, count in rows) if rows else lines.append("- None recorded.")
    lines.extend(["", "## Limits", "", *[f"- {item}" for item in summary["limitations"]], ""])
    return "\n".join(lines)
