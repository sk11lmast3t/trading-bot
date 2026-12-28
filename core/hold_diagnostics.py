"""Offline diagnostics for the decision-log HOLD / skip funnel.

Pure functions over rows read from ``logs/decisions.csv``. This module never
writes the log and never touches the live bot. It answers three questions:

* How many evaluated signals ended in HOLD, skip, entry or an unknown state?
* Which stage (skill/strategy rejection, cost filter, risk governor, sizing,
  execution) stopped each row?
* Why did individual strategies produce no candidate (``strategy_skip_reasons``)?

Counts are observational diagnostics only. Malformed or missing fields are
reported, never guessed or fabricated.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Iterable, Mapping

import pandas as pd

SKIP_PREFIX = "skipped:"
EXECUTED_STATUSES = frozenset({"entered", "closed"})

_SKIP_CATEGORY_BY_PREFIX = (
    ("risk/reward", "risk_reward"),
    ("volume filter", "volume_filter"),
    ("orderbook_imbalance", "orderbook_unavailable"),
    ("cost-aware filter", "cost_filter"),
    ("cost:", "cost_filter"),
    ("cost", "cost_filter"),
    ("gru_filter:", "gru_filter"),
    ("risk:", "risk_governor"),
    ("position_open", "position_open"),
    ("max_positions", "max_positions"),
    ("long_only", "long_only"),
    ("trend_sr_sizing:", "trend_sr_sizing"),
    ("adaptive_risk:", "adaptive_risk"),
    ("rr_sizing:", "sizing"),
    ("zero_size", "sizing"),
    ("max_position_notional", "sizing"),
    ("stop_risk:", "stop_risk"),
    ("portfolio_heat:", "portfolio_heat"),
    ("maker_", "order_execution"),
    ("entry_", "order_execution"),
    ("stop_loss_rejected", "order_execution"),
    ("error:", "execution_error"),
)


def _text(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def classify_status(status) -> str:
    """Map a decision row ``status`` string to a stable funnel category."""
    raw = _text(status)
    lower = raw.lower()
    if not lower:
        return "missing_status"
    if lower in EXECUTED_STATUSES:
        return "executed"
    if lower.startswith("unknown:"):
        return "unknown_state"
    if not lower.startswith(SKIP_PREFIX):
        return "other_status"
    detail = lower[len(SKIP_PREFIX):].strip()
    if detail == "hold":
        return "hold_no_candidate"
    if detail in EXECUTED_STATUSES:
        return "other_status"
    for prefix, category in _SKIP_CATEGORY_BY_PREFIX:
        if detail.startswith(prefix):
            return category
    return "other_skip"


def classify_strategy_reason(reason) -> str:
    """Bucket a free-form ``strategy_skip_reasons`` value."""
    low = _text(reason).lower()
    if not low:
        return "missing_reason"
    if low in ("not_enough_bars",):
        return "insufficient_history"
    if low in ("stale_or_forming_data", "invalid_htf_context"):
        return "data_unavailable_or_stale"
    if low in ("p_below_min", "counter_trend_low_p", "ev_not_positive"):
        return "probability_or_ev"
    if low == "no_setup":
        return "no_valid_setup"
    if low == "flow_unavailable_or_conflicting":
        return "flow_unavailable_or_conflicting"
    if "incompatible with strategy holding horizon" in low:
        return "timeframe_incompatible"
    if "requires " in low and "completed candles" in low:
        return "insufficient_history"
    if any(token in low for token in (
            "no candle data returned", "stale last completed candle",
            "no completed candles", "fetch/evaluation data error",
            "unsupported timeframe", "order-book", "orderbook")):
        if "order-book" in low or "orderbook" in low:
            return "orderbook_unavailable"
        return "data_unavailable_or_stale"
    if "risk/reward" in low:
        return "risk_reward"
    if "cost-aware filter" in low or "net reward" in low or "reward:risk" in low \
            or "below minimum" in low:
        return "cost_filter"
    if "volume" in low:
        return "volume_filter"
    if "btc itself is the configured leader" in low:
        return "leader_no_rotation"
    if "strategy error" in low:
        return "strategy_error"
    return "other"


def parse_skip_reasons(raw) -> tuple[dict[str, str], str | None]:
    """Parse ``strategy_skip_reasons`` JSON into a dict of reason strings.

    Returns ``(reasons, error)`` where ``error`` is ``None`` or one of
    ``invalid_json`` / ``not_a_json_object``. Never raises on bad row data.
    """
    if isinstance(raw, Mapping):
        return {str(k): ([_text(item) for item in v] if isinstance(v, list) else _text(v))
                for k, v in raw.items()}, None
    text = _text(raw)
    if not text:
        return {}, None
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return {}, "invalid_json"
    if not isinstance(parsed, dict):
        return {}, "not_a_json_object"
    return {str(k): ([_text(item) for item in v] if isinstance(v, list) else _text(v))
            for k, v in parsed.items()}, None


def _sorted_counts(counter: Counter) -> dict[str, int]:
    return dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def _parse_ts(value):
    text = _text(value)
    if not text:
        return None
    ts = pd.to_datetime(text, errors="coerce", utc=True)
    if pd.isna(ts):
        return None
    return ts


def _empty_entity() -> dict:
    return {"rows": 0, "skipped": 0, "hold": 0, "executed": 0,
            "status_categories": Counter()}


def _finish_entity(entity: dict, top_n: int) -> dict:
    categories = _sorted_counts(entity["status_categories"])
    top = next(iter(categories), None)
    return {
        "rows": entity["rows"], "skipped": entity["skipped"], "hold": entity["hold"],
        "executed": entity["executed"], "top_status_category": top,
        "status_categories": categories,
    }


def analyze_decisions(rows: Iterable[Mapping], *, top_n: int = 20) -> dict:
    """Build a JSON-serialisable HOLD/skip funnel summary from decision rows."""
    top_n = int(top_n)
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    rows = list(rows)
    signals = Counter()
    outcomes = Counter()
    statuses = Counter()
    status_categories = Counter()
    skip_categories = Counter()
    hold_status_categories = Counter()
    hold_reason_categories = Counter()
    hold_reason_exact = Counter()
    reason_categories_total = Counter()
    reason_exact_total = Counter()
    reason_by_key = defaultdict(Counter)
    reason_key_totals = Counter()
    reason_totals_by_category = Counter()
    reasons_by_key_category = defaultdict(Counter)
    parse_errors = Counter()
    symbols = defaultdict(_empty_entity)
    strategies = defaultdict(_empty_entity)
    timeframes = Counter()
    first_ts = last_ts = None
    funnel = {"total_rows": len(rows), "skipped_rows": 0, "hold_signal_rows": 0,
              "actionable_signal_rows": 0, "executed_rows": 0, "unknown_rows": 0,
              "other_rows": 0}

    for row in rows:
        if not isinstance(row, Mapping):
            parse_errors["non_mapping_row"] += 1
            continue
        status = _text(row.get("status"))
        signal = _text(row.get("signal")).upper() or "(missing)"
        category = classify_status(status)
        if signal == "HOLD":
            outcome = "hold_no_candidate" if category == "hold_no_candidate" else "hold_with_status"
        elif signal in ("LONG", "SHORT"):
            outcome = "trade_rejected" if status.lower().startswith(SKIP_PREFIX) else (
                "trade_executed" if category == "executed" else "trade_other")
        else:
            outcome = "unknown_signal"
        outcomes[outcome] += 1
        signals[signal] += 1
        statuses[status or "(blank)"] += 1
        status_categories[category] += 1
        symbol = _text(row.get("symbol")) or "(missing)"
        strategy = _text(row.get("strategy")) or "(none)"
        timeframe = _text(row.get("timeframe")) or "(missing)"
        timeframes[timeframe] += 1
        ts = _parse_ts(row.get("ts"))
        if ts is not None:
            first_ts = ts if first_ts is None or ts < first_ts else first_ts
            last_ts = ts if last_ts is None or ts > last_ts else last_ts

        if status.lower().startswith(SKIP_PREFIX):
            funnel["skipped_rows"] += 1
            skip_categories[category] += 1
        if signal == "HOLD":
            funnel["hold_signal_rows"] += 1
            hold_status_categories[category] += 1
        if signal in ("LONG", "SHORT"):
            funnel["actionable_signal_rows"] += 1
        if category == "executed":
            funnel["executed_rows"] += 1
        elif category == "unknown_state":
            funnel["unknown_rows"] += 1
        elif not (status.lower().startswith(SKIP_PREFIX)):
            funnel["other_rows"] += 1

        for entity_map, key in ((symbols, symbol), (strategies, strategy)):
            entity = entity_map[key]
            entity["rows"] += 1
            if status.lower().startswith(SKIP_PREFIX):
                entity["skipped"] += 1
            if signal == "HOLD":
                entity["hold"] += 1
            if category == "executed":
                entity["executed"] += 1
            entity["status_categories"][category] += 1

        reasons, err = parse_skip_reasons(row.get("strategy_skip_reasons"))
        if err:
            parse_errors[err] += 1
        hold_row = signal == "HOLD"
        for key, values in reasons.items():
            for reason in values if isinstance(values, list) else [values]:
                reason_category = classify_strategy_reason(reason)
                reason_key_totals[key] += 1
                reason_categories_total[reason_category] += 1
                reason_exact_total[reason or "(blank)"] += 1
                reason_by_key[key][reason or "(blank)"] += 1
                reasons_by_key_category[key][reason_category] += 1
                if hold_row:
                    hold_reason_categories[reason_category] += 1
                    hold_reason_exact[reason or "(blank)"] += 1

    dropped = parse_errors.pop("non_mapping_row", 0)
    funnel["total_rows"] = len(rows) - dropped
    return {
        "total_rows": len(rows) - dropped,
        "top_n": top_n,
        "decision_outcomes": _sorted_counts(outcomes),
        "funnel": funnel,
        "signals": _sorted_counts(signals),
        "status_counts": _sorted_counts(statuses),
        "status_categories": _sorted_counts(status_categories),
        "skip_categories": _sorted_counts(skip_categories),
        "hold_status_categories": _sorted_counts(hold_status_categories),
        "hold_strategy_reason_categories": _sorted_counts(hold_reason_categories),
        "hold_strategy_reason_top": [
            {"reason": reason, "count": count}
            for reason, count in sorted(hold_reason_exact.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
        ],
        "strategy_reason_categories": _sorted_counts(reason_categories_total),
        "strategy_reason_top": [
            {"reason": reason, "count": count}
            for reason, count in sorted(reason_exact_total.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
        ],
        "strategy_keys": _sorted_counts(reason_key_totals),
        "strategy_reason_counts": _sorted_counts(reason_exact_total),
        "hold_strategy_reason_counts": _sorted_counts(hold_reason_exact),
        "strategy_reason_counts_by_key": {key: _sorted_counts(reason_by_key[key])
                                          for key in sorted(reason_by_key)},
        "strategy_reasons_by_key": {
            key: {
                "categories": _sorted_counts(reasons_by_key_category[key]),
                "top": [
                    {"reason": reason, "count": count}
                    for reason, count in sorted(reason_by_key[key].items(),
                                                key=lambda kv: (-kv[1], kv[0]))[:top_n]
                ],
            }
            for key in sorted(reason_by_key)
        },
        "by_symbol": {key: _finish_entity(symbols[key], top_n) for key in sorted(symbols)},
        "by_strategy": {key: _finish_entity(strategies[key], top_n) for key in sorted(strategies)},
        "by_timeframe": _sorted_counts(timeframes),
        "parse_errors": _sorted_counts(parse_errors),
        "window": {
            "first_ts": first_ts.isoformat() if first_ts is not None else None,
            "last_ts": last_ts.isoformat() if last_ts is not None else None,
        },
    }


def read_decisions_csv(path: str) -> list[dict]:
    """Read a decision CSV with UTF-8 BOM tolerance; never raises on blank rows."""
    import csv
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def _pct(part: int, total: int) -> str:
    return f"{(100.0 * part / total):.1f}%" if total else "n/a"


def render_markdown(summary: Mapping, *, source: str = "", generated_at: str | None = None) -> str:
    generated_at = generated_at or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    total = int(summary["total_rows"])
    funnel = summary["funnel"]
    lines = [
        "# HOLD / Skip Funnel Diagnostics",
        "",
        f"- Generated: {generated_at}",
        f"- Source: `{source or '(unspecified)'}`",
        f"- Window: {summary['window']['first_ts'] or 'n/a'} -> {summary['window']['last_ts'] or 'n/a'}",
        f"- Decision rows: {total}",
        "",
        "## Funnel",
        "",
        "| Stage | Rows | Share |",
        "|---|---:|---:|",
    ]
    for label, key in (
        ("Decision rows", "total_rows"),
        ("Skipped statuses", "skipped_rows"),
        ("HOLD signal rows", "hold_signal_rows"),
        ("Actionable signal rows (LONG/SHORT)", "actionable_signal_rows"),
        ("Executed (entered/closed)", "executed_rows"),
        ("Unknown state", "unknown_rows"),
        ("Other status", "other_rows"),
    ):
        value = int(funnel.get(key, 0))
        lines.append(f"| {label} | {value} | {_pct(value, total)} |")
    lines += ["", "## Signals", "", "| Signal | Rows | Share |", "|---|---:|---:|"]
    for key, value in summary["signals"].items():
        lines.append(f"| {key} | {value} | {_pct(value, total)} |")

    def _category_table(title: str, counts: Mapping[str, int], denominator: int) -> None:
        lines.extend(["", f"## {title}", ""])
        if not counts:
            lines.append("_No matching rows/reasons._")
            return
        lines.extend(["| Category | Count | Share |", "|---|---:|---:|"])
        for key, value in counts.items():
            lines.append(f"| {key} | {value} | {_pct(value, denominator)} |")

    _category_table("Skipped rows by stage", summary["skip_categories"], funnel["skipped_rows"])
    _category_table("Decision outcomes", summary["decision_outcomes"], total)
    _category_table("HOLD-signal rows by status stage", summary["hold_status_categories"],
                    funnel["hold_signal_rows"])
    _category_table("Strategy skip reasons (HOLD rows)", summary["hold_strategy_reason_categories"],
                    sum(summary["hold_strategy_reason_categories"].values()))
    _category_table("Strategy skip reasons (all rows)", summary["strategy_reason_categories"],
                    sum(summary["strategy_reason_categories"].values()))

    lines += ["", "## Top exact strategy skip reasons", ""]
    top = summary["strategy_reason_top"]
    if not top:
        lines.append("_No strategy_skip_reasons entries._")
    else:
        lines.extend(["| Reason | Count |", "|---|---:|"])
        for item in top:
            reason = str(item["reason"]).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {reason} | {item['count']} |")

    for title, section in (("By symbol", "by_symbol"), ("By strategy", "by_strategy")):
        lines += ["", f"## {title}", "",
                  "| Key | Rows | Skipped | HOLD | Executed | Top stage |", "|---|---:|---:|---:|---:|---|"]
        for key, entry in summary[section].items():
            lines.append(
                f"| {key} | {entry['rows']} | {entry['skipped']} | {entry['hold']} | "
                f"{entry['executed']} | {entry['top_status_category'] or 'n/a'} |")

    lines += ["", "## Top statuses", "", "| Status | Count |", "|---|---:|"]
    for status, count in list(summary["status_counts"].items())[:summary["top_n"]]:
        text = str(status).replace("|", "\\|")
        lines.append(f"| {text} | {count} |")

    lines += ["", "## Data quality", ""]
    if summary["parse_errors"]:
        for key, value in summary["parse_errors"].items():
            lines.append(f"- `{key}`: {value}")
    else:
        lines.append("- No malformed `strategy_skip_reasons` JSON or rows detected.")
    lines += [
        "",
        "Notes:",
        "- Observational diagnostics only; no performance or profitability claim.",
        "- `strategy_skip_reasons` can list several strategies per decision row, so reason counts may exceed row counts.",
        "- Missing fields are labelled `(missing)` / `(blank)`; no counts are inferred or fabricated.",
        "",
    ]
    return "\n".join(lines)


def render_csv(summary: Mapping) -> str:
    """Long-form deterministic CSV: section,key,count."""
    rows = []
    for key, value in summary["funnel"].items():
        rows.append(("funnel", key, value))
    for section in ("signals", "status_counts", "decision_outcomes", "status_categories", "skip_categories", "hold_status_categories",
                    "hold_strategy_reason_categories", "strategy_reason_categories",
                    "strategy_keys", "strategy_reason_counts", "hold_strategy_reason_counts",
                    "parse_errors", "by_timeframe"):
        for key, value in summary[section].items():
            rows.append((section, key, value))
    for key, entry in summary["by_symbol"].items():
        rows.append(("by_symbol", f"{key}|rows", entry["rows"]))
        rows.append(("by_symbol", f"{key}|skipped", entry["skipped"]))
        rows.append(("by_symbol", f"{key}|hold", entry["hold"]))
        rows.append(("by_symbol", f"{key}|executed", entry["executed"]))
    for key, entry in summary["by_strategy"].items():
        rows.append(("by_strategy", f"{key}|rows", entry["rows"]))
        rows.append(("by_strategy", f"{key}|skipped", entry["skipped"]))
        rows.append(("by_strategy", f"{key}|hold", entry["hold"]))
        rows.append(("by_strategy", f"{key}|executed", entry["executed"]))
    for section in ("by_symbol", "by_strategy"):
        for key, entry in summary[section].items():
            for category, count in entry["status_categories"].items():
                rows.append((section + "_status_categories", f"{key}|{category}", count))
    for key, entry in summary["strategy_reasons_by_key"].items():
        for category, count in entry["categories"].items():
            rows.append(("strategy_reason_categories_by_key", f"{key}|{category}", count))
    for key, counts in summary["strategy_reason_counts_by_key"].items():
        for reason, count in counts.items():
            rows.append(("strategy_reason_counts_by_key", f"{key}|{reason}", count))
    lines = ["section,key,count"]
    for section, key, count in rows:
        key_text = str(key).replace('"', '""')
        lines.append(f'{section},"{key_text}",{count}')
    return "\n".join(lines) + "\n"
