"""Pytest coverage for offline HOLD/skip funnel diagnostics."""
from __future__ import annotations

import io
import json

import pandas as pd
import pytest

from core import hold_diagnostics as H
from scripts import hold_funnel_report as CLI


def _row(**kw):
    base = {"ts": "2026-12-01T00:00:00+00:00", "symbol": "BTC/USDT",
            "strategy": "ema_rsi_atr", "timeframe": "5m", "signal": "HOLD",
            "status": "skipped:hold", "strategy_skip_reasons": "{}"}
    base.update(kw)
    return base


def _rows():
    return [
        _row(strategy_skip_reasons=json.dumps({
            "ema_rsi_atr@5m": "requires 60 completed candles; found 30",
            "kairi_disparity@1h": "incompatible with strategy holding horizon",
        })),
        _row(signal="LONG", status="skipped:cost:net_reward_0.0123%", symbol="ETH/USDT",
             strategy="momentum_scalper",
             strategy_skip_reasons=json.dumps({
                 "momentum_scalper@5m": "cost-aware filter: net reward 0.0100% below minimum 0.0200%",
             })),
        _row(signal="LONG", status="skipped:risk:daily_loss_limit", symbol="ETH/USDT",
             strategy="momentum_scalper", strategy_skip_reasons=""),
        _row(signal="SHORT", status="skipped:position_open", symbol="SOL/USDT",
             strategy="grid_scalper", strategy_skip_reasons=""),
        _row(signal="LONG", status="entered", symbol="SOL/USDT", strategy="grid_scalper",
             strategy_skip_reasons=""),
        _row(signal="LONG", status="closed", symbol="SOL/USDT", strategy="grid_scalper",
             strategy_skip_reasons=""),
        _row(status="skipped:hold", strategy_skip_reasons="{bad json"),
        _row(status="", signal="", symbol="", strategy="", timeframe="", strategy_skip_reasons=""),
        _row(status="unknown:maker_entry_order"),
        _row(status="skipped:hold", strategy_skip_reasons="[]"),
    ]


def test_classifiers_cover_expected_buckets():
    pairs = {
        "entered": "executed", "closed": "executed", "unknown:entry_order": "unknown_state",
        "": "missing_status", "skipped:hold": "hold_no_candidate",
        "skipped:cost:net_reward_0.01%": "cost_filter",
        "skipped:gru_filter:long": "gru_filter", "skipped:risk:cooldown": "risk_governor",
        "skipped:position_open": "position_open", "skipped:max_positions": "max_positions",
        "skipped:long_only": "long_only", "skipped:trend_sr_sizing:no_edge": "trend_sr_sizing",
        "skipped:adaptive_risk:no_edge": "adaptive_risk", "skipped:rr_sizing:no_rr": "sizing",
        "skipped:zero_size": "sizing", "skipped:max_position_notional": "sizing",
        "skipped:stop_risk:too_wide": "stop_risk", "skipped:portfolio_heat:hot": "portfolio_heat",
        "skipped:maker_rejected": "order_execution", "skipped:entry_not_filled": "order_execution",
        "skipped:stop_loss_rejected": "order_execution", "skipped:error:boom": "execution_error",
        "skipped:something_new": "other_skip",
    }
    for status, expected in pairs.items():
        assert H.classify_status(status) == expected, status
    reason_cases = {
        "requires 60 completed candles; found 30": "insufficient_history",
        "incompatible with strategy holding horizon": "timeframe_incompatible",
        "stale last completed candle": "data_unavailable_or_stale",
        "public order-book data unavailable": "orderbook_unavailable",
        "cost-aware filter: net reward below minimum": "cost_filter",
        "volume confirmation failed": "volume_filter",
        "BTC itself is the configured leader, so no peer rotation applies": "leader_no_rotation",
        "strategy error: ValueError": "strategy_error",
        "": "missing_reason", "brand new reason": "other",
    }
    for reason, expected in reason_cases.items():
        assert H.classify_strategy_reason(reason) == expected, reason


def test_parse_skip_reasons_handles_valid_and_malformed():
    assert H.parse_skip_reasons('{"a@5m": "x"}') == ({"a@5m": "x"}, None)
    assert H.parse_skip_reasons({"a@5m": None}) == ({"a@5m": ""}, None)
    assert H.parse_skip_reasons("") == ({}, None)
    assert H.parse_skip_reasons("{bad") == ({}, "invalid_json")
    assert H.parse_skip_reasons("[]") == ({}, "not_a_json_object")
    assert H.parse_skip_reasons("3") == ({}, "not_a_json_object")


def test_analyze_decisions_funnel_and_hold_breakdown():
    summary = H.analyze_decisions(_rows(), top_n=5)
    f = summary["funnel"]
    assert summary["total_rows"] == f["total_rows"] == 10
    assert f["skipped_rows"] == 6
    assert f["hold_signal_rows"] == 4
    assert f["actionable_signal_rows"] == 5
    assert f["executed_rows"] == 2
    assert f["unknown_rows"] == 1
    assert f["other_rows"] == 1
    assert summary["signals"] == {"HOLD": 4, "LONG": 4, "SHORT": 1, "(missing)": 1}
    assert summary["skip_categories"] == {
        "hold_no_candidate": 3, "cost_filter": 1, "position_open": 1, "risk_governor": 1}
    assert summary["hold_status_categories"] == {"hold_no_candidate": 3, "unknown_state": 1}
    assert summary["hold_strategy_reason_categories"] == {
        "insufficient_history": 1, "timeframe_incompatible": 1}
    assert summary["strategy_reason_categories"] == {
        "insufficient_history": 1, "timeframe_incompatible": 1, "cost_filter": 1}
    assert summary["strategy_reason_top"][0]["count"] == 1
    assert summary["strategy_keys"]["ema_rsi_atr@5m"] == 1
    assert summary["strategy_reasons_by_key"]["ema_rsi_atr@5m"]["categories"] == {
        "insufficient_history": 1}
    assert summary["parse_errors"] == {"invalid_json": 1, "not_a_json_object": 1}
    assert summary["window"]["first_ts"].startswith("2026-12-01T00:00:00")
    btc = summary["by_symbol"]["BTC/USDT"]
    assert btc["rows"] == 4 and btc["skipped"] == 3 and btc["hold"] == 4
    assert btc["top_status_category"] == "hold_no_candidate"
    sol = summary["by_symbol"]["SOL/USDT"]
    assert sol["rows"] == 3 and sol["executed"] == 2 and sol["top_status_category"] == "executed"
    missing = summary["by_symbol"]["(missing)"]
    assert missing["rows"] == 1 and missing["skipped"] == 0
    assert summary["by_strategy"]["grid_scalper"]["executed"] == 2
    assert summary["by_strategy"]["(none)"]["rows"] == 1
    assert summary["by_timeframe"]["5m"] == 9 and summary["by_timeframe"]["(missing)"] == 1


def test_empty_rows_is_safe():
    summary = H.analyze_decisions([])
    assert summary["total_rows"] == 0
    assert summary["window"] == {"first_ts": None, "last_ts": None}
    md = H.render_markdown(summary, source="empty.csv")
    assert "Decision rows: 0" in md and "_No strategy_skip_reasons entries._" in md
    assert "n/a" in md


def test_render_markdown_and_csv(tmp_path, capsys):
    summary = H.analyze_decisions(_rows(), top_n=5)
    md = H.render_markdown(summary, source="x.csv", generated_at="2026-12-25 00:00 UTC")
    assert "# HOLD / Skip Funnel Diagnostics" in md and "| Skipped statuses | 6 | 60.0% |" in md
    assert "cost_filter" in md and "invalid_json" in md and "HOLD-signal rows" in md
    csv_text = H.render_csv(summary)
    frame = pd.read_csv(io.StringIO(csv_text))
    assert set(frame.columns) == {"section", "key", "count"}
    assert ((frame.section == "funnel") & (frame.key == "total_rows")).any()

    csv_path = tmp_path / "decisions.csv"
    pd.DataFrame(_rows()).to_csv(csv_path, index=False, encoding="utf-8-sig")
    out, csv_out = tmp_path / "report.md", tmp_path / "report.csv"
    argv = ["--decisions", str(csv_path), "--out", str(out), "--csv", str(csv_out), "--top", "5"]
    assert CLI.main(argv) == 0
    assert "HOLD / Skip Funnel Diagnostics" in out.read_text(encoding="utf-8")
    assert 'funnel,"total_rows",10' in csv_out.read_text(encoding="utf-8")
    capsys.readouterr()
    with pytest.raises(SystemExit):
        CLI.main(argv)
    assert CLI.main(["--decisions", str(tmp_path / "absent.csv")]) == 2
    assert "not found" in capsys.readouterr().err
    with pytest.raises(ValueError):
        H.analyze_decisions([], top_n=0)
