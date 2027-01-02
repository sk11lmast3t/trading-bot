"""Summarize structured per-symbol signal funnel rows from decisions.csv."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _quantile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low, high = math.floor(pos), math.ceil(pos)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def _stats(values):
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None,
                "median": None, "p75": None, "p90": None}
    return {"count": len(values), "min": min(values), "max": max(values),
            "mean": sum(values) / len(values), "median": _quantile(values, 0.5),
            "p75": _quantile(values, 0.75), "p90": _quantile(values, 0.9)}


def analyze_rows(rows):
    stage_counts = defaultdict(Counter)
    stage_reasons = defaultdict(Counter)
    contextual_rejections = Counter()
    probabilities = defaultdict(list)
    global_probabilities = []
    probability_semantics = Counter()
    probability_calibration = Counter()
    evaluations = 0
    legacy_reasons = Counter()
    for row in rows:
        evaluations += 1
        try:
            events = json.loads(row.get("signal_funnel_json") or "[]")
        except (TypeError, ValueError):
            events = []
        if not isinstance(events, list):
            events = []
        for event in events:
            if not isinstance(event, dict) or not event.get("stage"):
                continue
            stage = str(event["stage"])
            passed = event.get("passed")
            outcome = "passed" if passed is True else (
                "failed" if passed is False else "not_evaluated")
            stage_counts[stage][outcome] += 1
            reason = event.get("reason")
            if reason:
                stage_reasons[stage][str(reason)] += 1
                if passed is False:
                    contextual_rejections[(
                        str(event.get("symbol") or row.get("symbol") or "(missing)"),
                        str(event.get("direction") or "(unknown)"),
                        str(event.get("strategy_id") or row.get("strategy_id") or "(missing)"),
                        str(event.get("engine_id") or row.get("engine_id") or "(missing)"),
                        str(event.get("setup_id") or "(none)"), stage, str(reason),
                    )] += 1
            if stage == "probability_calculated" and passed is True:
                values = event.get("values")
                values = values if isinstance(values, dict) else {}
                value = _number(values.get("value"))
                if value is not None and 0 <= value <= 1:
                    symbol = str(event.get("symbol") or row.get("symbol") or "(missing)")
                    engine = str(event.get("engine_id") or row.get("engine_id") or "(missing)")
                    direction = str(event.get("direction") or "(unknown)")
                    probabilities[("symbol", symbol)].append(value)
                    probabilities[("engine", engine)].append(value)
                    probabilities[("direction", direction)].append(value)
                    global_probabilities.append(value)
                    probability_semantics[str(values.get("semantics") or "(missing)")] += 1
                    probability_calibration[str(values.get("calibration") or "(missing)")] += 1
        if not events:
            try:
                reasons = json.loads(row.get("strategy_skip_reasons") or "{}")
            except (TypeError, ValueError):
                reasons = {}
            if isinstance(reasons, dict):
                for raw_reason in reasons.values():
                    reason = raw_reason if isinstance(raw_reason, str) else str(raw_reason)
                    if isinstance(reason, str) and reason:
                        legacy_reasons[reason] += 1
                        if reason == "not_hour_boundary":
                            stage_counts["hourly_evaluation_boundary"]["failed"] += 1
                            stage_counts["candidate_setup_detected"]["not_evaluated"] += 1
                        elif reason == "no_setup":
                            stage_counts["hourly_evaluation_boundary"]["passed"] += 1
                            stage_counts["candidate_setup_detected"]["failed"] += 1
                        elif reason == "not_enough_bars":
                            stage_counts["sufficient_candle_history"]["failed"] += 1
                        elif reason == "stale_or_forming_data":
                            stage_counts["fresh_market_data"]["failed"] += 1
                        elif reason == "invalid_htf_context":
                            stage_counts["higher_timeframe_context"]["failed"] += 1
                        elif reason in ("p_below_min", "counter_trend_low_p"):
                            stage_counts["probability_threshold"]["failed"] += 1
                        elif reason == "ev_not_positive":
                            stage_counts["expected_value_calculation"]["failed"] += 1
    stages = {stage: dict(counts) for stage, counts in sorted(stage_counts.items())}
    reasons = {stage: dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
               for stage, counts in sorted(stage_reasons.items())}
    distributions = {}
    for (group, key), values in sorted(probabilities.items()):
        distributions.setdefault(group, {})[key] = _stats(values)
    def count(stage, outcome):
        return int(stage_counts.get(stage, {}).get(outcome, 0))

    risk_qualified = min(count("position_sizing", "passed"),
                         count("leverage_liquidation_safety", "passed"),
                         count("portfolio_exposure_and_heat", "passed"))
    metrics = {
        "total_evaluations": evaluations,
        "valid_data_evaluations": count("fresh_market_data", "passed"),
        "candidate_setups_detected": count("candidate_setup_detected", "passed"),
        "probability_qualified_setups": count("probability_threshold", "passed"),
        "positive_ev_setups": count("expected_value_calculation", "passed"),
        "risk_qualified_setups": risk_qualified,
        "execution_qualified_setups": count("minimum_exchange_order", "passed"),
        "rejected_by_probability": count("probability_threshold", "failed"),
        "rejected_by_ev": count("expected_value_calculation", "failed"),
        "rejected_by_stop_or_liquidation": count("leverage_liquidation_safety", "failed"),
        "rejected_by_minimum_order": count("minimum_exchange_order", "failed"),
        "other_rejection_events": sum(
            failed for stage, counts in stage_counts.items()
            if stage not in {"probability_threshold", "expected_value_calculation",
                             "leverage_liquidation_safety", "minimum_exchange_order"}
            for failed in (counts.get("failed", 0),)
        ),
        "orders_submitted": count("order_submitted", "passed"),
        "fills": count("order_filled", "passed"),
    }
    return {
        "total_evaluations": evaluations,
        "metrics": metrics,
        "stages": stages,
        "stage_reasons": reasons,
        "contextual_rejections": [
            {"symbol": key[0], "direction": key[1], "strategy_id": key[2],
             "engine_id": key[3], "setup_id": key[4], "stage": key[5],
             "reason": key[6], "count": count}
            for key, count in sorted(contextual_rejections.items(),
                                     key=lambda item: (-item[1], item[0]))
        ],
        "probability": _stats(global_probabilities),
        "probability_at_or_above_65_pct": sum(value >= 0.65 for value in global_probabilities),
        "probability_below_65_pct": sum(value < 0.65 for value in global_probabilities),
        "probability_by": distributions,
        "probability_semantics": dict(probability_semantics),
        "probability_calibration_status": dict(probability_calibration),
        "legacy_strategy_reasons": dict(sorted(legacy_reasons.items(),
                                                key=lambda item: (-item[1], item[0]))),
    }


def render_markdown(summary, *, source):
    def n(value):
        return "n/a" if value is None else f"{value:.4f}"

    lines = ["# Paper Signal Funnel Diagnostic", "", f"Source: `{source}`", "",
             f"Evaluations: **{summary['total_evaluations']}**", "",
             "## Diagnostic metrics", "", "| Metric | Result |", "|---|---:|"]
    for key, value in summary["metrics"].items():
        lines.append(f"| {key.replace('_', ' ')} | {value} |")
    lines.extend([
        "",
        "## Stage outcomes", "", "| Stage | Passed | Failed | Not evaluated |", "|---|---:|---:|---:|",
    ])
    for stage, counts in summary["stages"].items():
        lines.append(f"| {stage} | {counts.get('passed', 0)} | {counts.get('failed', 0)} | "
                     f"{counts.get('not_evaluated', 0)} |")
    lines.extend(["", "## Probability outputs", "",
                  f"Count: {summary['probability']['count']}",
                  f"Min / max: {n(summary['probability']['min'])} / {n(summary['probability']['max'])}",
                  f"Mean / median: {n(summary['probability']['mean'])} / {n(summary['probability']['median'])}",
                  f"75th / 90th percentile: {n(summary['probability']['p75'])} / "
                  f"{n(summary['probability']['p90'])}",
                  f"Below 65%: {summary['probability_below_65_pct']}",
                  f"At or above 65%: {summary['probability_at_or_above_65_pct']}", "",
                  f"Recorded probability semantics: {summary['probability_semantics'] or 'n/a'}",
                  f"Calibration status: {summary['probability_calibration_status'] or 'n/a'}", "",
                  "Probability groups are reported only where a finite model output was recorded. "
                  "A model output is not evidence of calibration unless independent chronological "
                  "out-of-sample calibration evidence is recorded.", ""])
    for group, entries in summary["probability_by"].items():
        lines.extend([f"### By {group}", "", "| Group | Count | Min | Max | Mean | Median | p75 | p90 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for key, stats in entries.items():
            lines.append(f"| {key} | {stats['count']} | {n(stats['min'])} | {n(stats['max'])} | "
                         f"{n(stats['mean'])} | {n(stats['median'])} | {n(stats['p75'])} | "
                         f"{n(stats['p90'])} |")
        lines.append("")
    if summary["legacy_strategy_reasons"]:
        lines.extend(["## Legacy decision reasons", ""])
        for reason, count in summary["legacy_strategy_reasons"].items():
            lines.append(f"- `{reason}`: {count}")
        lines.append("")
    if summary["stage_reasons"]:
        lines.extend(["## Rejection reasons by stage", ""])
        for stage, reasons in summary["stage_reasons"].items():
            lines.append(f"### {stage}")
            for reason, count in reasons.items():
                lines.append(f"- `{reason}`: {count}")
            lines.append("")
    if summary.get("contextual_rejections"):
        lines.extend(["## Rejections by symbol, direction, strategy, setup, and reason", "",
                      "| Symbol | Direction | Strategy | Engine | Setup | Stage | Rejection | Count |",
                      "|---|---|---|---|---|---|---|---:|"])
        for item in summary["contextual_rejections"]:
            fields = [item[key].replace("|", "\\|") for key in
                      ("symbol", "direction", "strategy_id", "engine_id", "setup_id",
                       "stage", "reason")]
            lines.append("| " + " | ".join(fields) + f" | {item['count']} |")
        lines.append("")
    lines.extend(["## Interpretation", "",
                  "Stages marked not evaluated did not reject a candidate; an earlier stage "
                  "prevented them from running. Do not infer candidate probability statistics "
                  "from HOLD confidence fields.", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", default="logs/decisions.csv")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    source = Path(args.decisions)
    if not source.is_file():
        parser.error(f"decision log not found: {source}")
    try:
        with source.open(newline="", encoding="utf-8-sig") as stream:
            summary = analyze_rows(list(csv.DictReader(stream)))
    except (OSError, csv.Error) as exc:
        parser.error(f"could not read decision log: {exc}")
    text = render_markdown(summary, source=str(source))
    if args.out:
        target = Path(args.out)
        if target.exists():
            parser.error(f"refusing to overwrite existing report: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
