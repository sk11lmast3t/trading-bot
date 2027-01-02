from __future__ import annotations

import json

import pytest

from core.signal_funnel import REQUIRED_SIGNAL_STAGES, complete_funnel, record_stage
from scripts.signal_funnel_report import analyze_rows, render_markdown


def test_record_stage_is_json_safe_and_keeps_identity_fields():
    events = []
    event = record_stage(
        events, stage="probability_calculated", passed=True,
        symbol="BTC/USDT:USDT", strategy_id="trend_sr_prob",
        engine_id="single_strategy", setup_id="btc-setup-1", direction="LONG",
        values={"probability": 0.68, "invalid": float("nan")},
        timestamp="2027-01-01T00:00:00+00:00")
    assert event["timestamp"] == "2027-01-01T00:00:00+00:00"
    assert event["symbol"] == "BTC/USDT:USDT"
    assert event["setup_id"] == "btc-setup-1"
    assert event["values"] == {"probability": 0.68, "invalid": None}
    json.dumps(events, allow_nan=False)


def test_complete_funnel_marks_downstream_stages_not_evaluated():
    events = []
    record_stage(events, stage="candidate_setup_detected", passed=False,
                 symbol="ETH/USDT:USDT", strategy_id="trend_sr_prob",
                 engine_id="single_strategy", reason="no_setup")
    complete_funnel(events, symbol="ETH/USDT:USDT", strategy_id="trend_sr_prob",
                    engine_id="single_strategy")
    by_stage = {event["stage"]: event for event in events}
    assert tuple(by_stage) != ()
    assert set(by_stage) == set(REQUIRED_SIGNAL_STAGES)
    assert by_stage["candidate_setup_detected"]["reason"] == "no_setup"
    assert by_stage["order_filled"]["passed"] is None
    assert by_stage["order_filled"]["reason"] == "not_evaluated:upstream_stage"


def test_stage_outcome_rejects_integer_that_looks_like_a_boolean():
    with pytest.raises(ValueError, match="passed must be true, false, or null"):
        record_stage([], stage="candidate_setup_detected", passed=0,
                     symbol="BTC/USDT:USDT", strategy_id="trend_sr_prob",
                     engine_id="single_strategy")


def test_report_uses_only_recorded_probability_events_and_groups_them():
    rows = [{
        "symbol": "BTC/USDT:USDT",
        "signal": "LONG",
        "strategy_skip_reasons": "{}",
        "signal_funnel_json": json.dumps([
            {"stage": "probability_calculated", "passed": True,
             "symbol": "BTC/USDT:USDT", "engine_id": "single_strategy",
             "direction": "LONG", "values": {"value": 0.68}},
            {"stage": "probability_threshold", "passed": True, "reason": None},
            {"stage": "candidate_setup_detected", "passed": True, "reason": None,
             "symbol": "BTC/USDT:USDT", "direction": "LONG",
             "strategy_id": "trend_sr_prob", "engine_id": "single_strategy",
             "setup_id": "btc-1"},
        ]),
    }, {
        "symbol": "ETH/USDT:USDT",
        "signal": "HOLD",
        "signal_confidence": "0.0",
        "strategy_skip_reasons": '{"trend_sr_prob":"no_setup"}',
        "signal_funnel_json": json.dumps([
            {"stage": "candidate_setup_detected", "passed": False,
             "reason": "no_setup", "values": {}, "symbol": "ETH/USDT:USDT",
             "direction": "SHORT", "strategy_id": "breakout_retest_continuation",
             "engine_id": "breakout_retest_continuation", "setup_id": "eth-2"},
            {"stage": "probability_calculated", "passed": None,
             "reason": "not_evaluated:no_candidate", "values": {}},
        ]),
    }]
    report = analyze_rows(rows)
    assert report["total_evaluations"] == 2
    assert report["probability"]["count"] == 1
    assert report["probability"]["mean"] == 0.68
    assert report["probability_at_or_above_65_pct"] == 1
    assert report["probability_semantics"] == {"(missing)": 1}
    assert report["probability_calibration_status"] == {"(missing)": 1}
    assert report["probability_by"]["symbol"]["BTC/USDT:USDT"]["count"] == 1
    assert report["stages"]["candidate_setup_detected"] == {"passed": 1, "failed": 1}
    assert report["metrics"]["candidate_setups_detected"] == 1
    assert report["metrics"]["probability_qualified_setups"] == 1
    assert "not evidence of calibration" in render_markdown(report, source="fixture.csv")
    rejection = report["contextual_rejections"][0]
    assert rejection == {
        "symbol": "ETH/USDT:USDT", "direction": "SHORT",
        "strategy_id": "breakout_retest_continuation",
        "engine_id": "breakout_retest_continuation", "setup_id": "eth-2",
        "stage": "candidate_setup_detected", "reason": "no_setup", "count": 1,
    }
    assert "Rejections by symbol, direction, strategy, setup, and reason" in render_markdown(
        report, source="fixture.csv")


def test_legacy_reasons_identify_hourly_and_candidate_bottlenecks():
    rows = [
        {"signal_funnel_json": "", "strategy_skip_reasons":
         '{"trend_sr_prob":"not_hour_boundary"}'},
        {"signal_funnel_json": "", "strategy_skip_reasons":
         '{"trend_sr_prob":"no_setup"}'},
    ]
    report = analyze_rows(rows)
    assert report["stages"]["hourly_evaluation_boundary"] == {"failed": 1, "passed": 1}
    assert report["stages"]["candidate_setup_detected"] == {"failed": 1, "not_evaluated": 1}
    assert report["probability"]["count"] == 0
    assert "no_setup" in render_markdown(report, source="legacy.csv")


def test_report_ignores_malformed_probability_values_payload():
    report = analyze_rows([{
        "signal_funnel_json": json.dumps([{
            "stage": "probability_calculated", "passed": True,
            "values": "not-an-object",
        }]),
    }])
    assert report["probability"]["count"] == 0
