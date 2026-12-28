"""Regression tests for the independent review corrections. All inputs are local."""
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
import time

import numpy as np
import pandas as pd
import pytest

from core import data_coverage as coverage
from core import feedback_outbox as outbox
from core import hold_diagnostics as hold
from core.htf_context import compute_htf_context
from core.replay_accounting import (
    ReplayAccountingConfig, constrain_liquidation_plan, liquidation_price, mark_price_at,
)
from core.trend_sr_prob import WhaleFlow
from core.trend_sr_whale_proxy import VolumeShockWhaleFlow, _score_series
from core.whale_flow import VolumeShockWhaleProvider, volume_shock_scores
from scripts.fetch_trend_sr_history import ensure_isolated, file_name
from scripts import coverage_report


@pytest.mark.parametrize("side", [1, -1])
def test_liquidation_equity_equation_and_fees(side):
    price = liquidation_price(100, side, 10, .02, entry_cost_rate=.001,
                              exit_cost_rate=.002, liquidation_fee_rate=.003,
                              funding_cost_rate=.004)
    equity = 100 / 10 - 100 * (.001 + .004) + side * (price - 100)
    assert equity == pytest.approx(price * (.02 + .002 + .003))
    assert (price < 100) if side == 1 else (price > 100)


@pytest.mark.parametrize("side,stop", [(1, 95), (-1, 105)])
def test_sizing_uses_same_boundary_and_buffer(side, stop):
    plan = {"allowed": True, "leverage": 20., "notional": 1000., "margin": 50.}
    kwargs = dict(entry=100, stop=stop, side=side, maintenance_rate=.02,
                  entry_cost_rate=.001, exit_cost_rate=.001, liquidation_fee_rate=.002,
                  funding_reserve_rate=.005, buffer=.003)
    safe = constrain_liquidation_plan(plan, **kwargs)
    assert safe["allowed"] and safe["leverage"] < 20
    price = liquidation_price(100, side, safe["leverage"], .02, entry_cost_rate=.001,
                              exit_cost_rate=.001, liquidation_fee_rate=.002,
                              funding_cost_rate=.005)
    assert side * (stop - price) / 100 >= .003 - 1e-12
    assert safe["margin"] == pytest.approx(1000 / safe["leverage"])
    assert not constrain_liquidation_plan(plan, **{**kwargs, "stop": .01 if side == 1 else 210})["allowed"]
    assert not constrain_liquidation_plan(plan, **{**kwargs, "funding_reserve_rate": 2})["allowed"]


@pytest.mark.parametrize("kwargs", [
    {"maintenance_rate": float("nan")}, {"liquidation_fee_rate": -1},
    {"liquidation_buffer": float("inf")}, {"maintenance_rate": 1},
])
def test_invalid_accounting_config(kwargs):
    with pytest.raises(ValueError):
        ReplayAccountingConfig(**kwargs)


def test_zero_funding_mode_and_mark_order():
    assert not ReplayAccountingConfig(funding_mode="cost").active
    assert not ReplayAccountingConfig(funding_mode="none", funding_rate=.01).active
    assert ReplayAccountingConfig(funding_rate=.01).active
    idx = pd.to_datetime(["2026-01-01 00:00", "2026-01-01 00:10", "2026-01-01 00:05"])
    frame = pd.DataFrame({"close": [100, 110, 105]}, index=idx)
    assert mark_price_at(frame, "2026-01-01 00:16") == 110
    assert mark_price_at(frame, "2026-01-01 00:20") is None
    assert mark_price_at(pd.concat([frame, frame.iloc[:1]]), "2026-01-01 00:16") is None


def _worker(path, eid):
    box = outbox.FeedbackOutbox(path)
    def sender(event):
        # Local marker stands in for a transport side effect.
        with open(path + ".sent", "a", encoding="utf-8") as fh:
            fh.write(event.text + "\n")
        time.sleep(.05)
    box.deliver(eid, sender)


def test_concurrent_processes_and_restart(tmp_path):
    path = str(tmp_path / "events.jsonl")
    box = outbox.FeedbackOutbox(path)
    event = box.append("channel", "exact message", created_ts=12.25)
    ctx = multiprocessing.get_context("spawn")
    workers = [ctx.Process(target=_worker, args=(path, event.event_id)) for _ in range(3)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(30)
        assert worker.exitcode == 0
    assert (tmp_path / "events.jsonl.sent").read_text().splitlines() == ["exact message"]
    assert box.events()[event.event_id].attempts == 1
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: outbox.FeedbackOutbox(path).deliver(
            event.event_id, lambda e: pytest.fail("duplicate send")), range(3)))
    assert all(e.status == "delivered" for e in results)


def test_ambiguous_and_post_send_persistence_failure(tmp_path, monkeypatch):
    box = outbox.FeedbackOutbox(tmp_path / "events.jsonl")
    event = box.append("c", "text", created_ts=1)
    sent = []
    def timeout(e):
        sent.append(e.text)
        raise TimeoutError()
    assert box.deliver(event.event_id, timeout).status == "delivery_unknown"
    assert box.deliver(event.event_id, timeout).status == "delivery_unknown"
    assert sent == ["text"]
    second = box.append("c", "second", created_ts=2)
    original = outbox._append_line
    def fail_ack(path, record):
        if record.get("status") == "delivered":
            raise OSError("ack persistence failed")
        return original(path, record)
    monkeypatch.setattr(outbox, "_append_line", fail_ack)
    with pytest.raises(OSError):
        box.deliver(second.event_id, lambda e: sent.append(e.text))
    assert outbox.FeedbackOutbox(box.path).deliver(second.event_id, lambda e: pytest.fail()).status == "delivery_unknown"
    assert sent == ["text", "second"]


@pytest.mark.parametrize("ts", [float("nan"), float("inf"), -float("inf"), True])
def test_nonfinite_and_boolean_timestamps_rejected(tmp_path, ts):
    with pytest.raises(ValueError):
        outbox.FeedbackOutbox(tmp_path / "events").append("c", "text", created_ts=ts)
    legacy = tmp_path / "legacy"
    legacy.write_text(json.dumps({"channel": "c", "text": "text", "ts": ts}))
    with pytest.raises(ValueError):
        outbox.migrate_legacy_outbox(legacy, tmp_path / "dest")
    assert not (tmp_path / "dest").exists()


def test_migration_duplicate_collision_and_corruption(tmp_path, monkeypatch):
    legacy = tmp_path / "legacy"
    line = json.dumps({"channel": "c", "text": " a +1.25R\n ", "ts": 123})
    legacy.write_text(line + "\n" + line + "\n", encoding="utf-8")
    dest = tmp_path / "dest"
    original = outbox.os.replace
    monkeypatch.setattr(outbox.os, "replace", lambda *a: (_ for _ in ()).throw(OSError()))
    with pytest.raises(OSError):
        outbox.migrate_legacy_outbox(legacy, dest)
    assert not dest.exists()
    monkeypatch.setattr(outbox.os, "replace", original)
    events = outbox.migrate_legacy_outbox(legacy, dest)
    assert len(events) == 1 and events[0].text == " a +1.25R\n " and events[0].created_ts == 123
    assert outbox.migrate_legacy_outbox(legacy, dest) == events
    assert len(dest.read_text().splitlines()) == 2
    box = outbox.FeedbackOutbox(tmp_path / "other")
    event = box.append("c", "a", created_ts=1, event_id="fixed")
    with pytest.raises(ValueError):
        box.append("c", "b", created_ts=1, event_id=event.event_id)
    with open(box.path, "a") as fh:
        fh.write('{"broken":')
    with pytest.raises(ValueError):
        box.deliver(event.event_id, lambda e: pytest.fail())
    assert open(box.path).read().endswith('{"broken":')
    recovered = outbox.recover_journal(box.path, tmp_path / "recovered")
    assert recovered[event.event_id].text == "a"
    assert open(box.path).read().endswith('{"broken":')


def test_actual_decision_statuses_and_multiple_reasons():
    reasons = {"a@5m": ["risk/reward: stop-loss is missing or on the wrong side of entry",
                         "volume filter: last closed bar volume is 0.50x its 20-bar average, below 1.00x"],
               "orderbook_imbalance@5m": "public order-book data unavailable"}
    rows = [{"signal": "HOLD", "status": "skipped:orderbook_imbalance skipped: public order-book data unavailable",
             "strategy_skip_reasons": json.dumps(reasons)},
            {"signal": "LONG", "status": "skipped:risk/reward after costs 1.23 is below the configured minimum 2.00"},
            {"signal": "HOLD", "status": "skipped:hold"},
            {"signal": "SHORT", "status": "skipped:novel reason"}]
    result = hold.analyze_decisions(rows, top_n=1)
    assert result["skip_categories"] == {"hold_no_candidate": 1, "orderbook_unavailable": 1,
                                          "other_skip": 1, "risk_reward": 1}
    assert result["strategy_reason_categories"]["volume_filter"] == 1
    assert result["decision_outcomes"]["trade_rejected"] == 2
    md = hold.render_markdown(result)
    assert md.split("## Top statuses")[1].split("## Data quality")[0].count("\n|") == 3
    csv = hold.render_csv(result)
    for section in ("status_counts", "strategy_reason_counts_by_key", "decision_outcomes"):
        assert section in csv


@pytest.mark.parametrize("stamps,reason", [
    (["2026-01-01 00:01", "2026-01-01 00:06"], "off_grid_timestamps"),
    (["2026-01-01 00:00", "2026-01-01 00:01"], "off_grid_timestamps"),
    (["2026-01-01 00:00", "2026-01-01T00:05Z"], "inconsistent_timezone"),
    (["2026-01-01 00:00", None], "invalid_timestamp"),
    (["not a date"], "invalid_timestamp"),
])
def test_invalid_timestamps_fail_closed(stamps, reason):
    result = coverage.coverage_for_frame(stamps, required_months=1)
    assert result.status == "invalid_timestamps" and not result.eligible_for_splits
    assert reason in result.reasons


def test_coverage_missing_partial_and_invalid_files(tmp_path):
    idx = pd.date_range("2026-01-01", "2026-02-01", freq="5min", inclusive="left")
    full = coverage.coverage_for_frame(idx, required_months=1)
    assert full.status == "ok" and full.coverage_pct == 100
    partial = coverage.coverage_for_frame(idx.delete(10), required_months=1)
    assert partial.status == "thin" and partial.missing_bars == 1
    duplicate = coverage.coverage_for_frame(idx.append(idx[:1]), required_months=1)
    assert duplicate.status == "thin" and not duplicate.eligible_for_splits
    with pytest.raises(SystemExit) as exc:
        coverage_report.main(["--data", str(tmp_path / "absent")])
    assert exc.value.code != 0
    file = tmp_path / "X_USDT_5m.csv"
    pd.DataFrame({"timestamp": ["2026-01-01"], "open": [1], "high": [1],
                  "low": [1], "close": [np.nan], "volume": [1]}).to_csv(file, index=False)
    assert coverage.coverage_for_file(file).status == "invalid_history"
    file.write_text("wrong\n1\n")
    assert coverage.coverage_for_file(file).status == "invalid_history"


def test_proxy_api_and_complete_hours():
    idx = pd.date_range("2026-01-01", periods=12 * 60, freq="5min", tz="UTC")
    rng = np.random.default_rng(7)
    frame = pd.DataFrame({"open": 100., "close": 101., "volume": rng.uniform(1, 5, len(idx))}, index=idx)
    flow = VolumeShockWhaleFlow({"X": frame})
    assert isinstance(flow, WhaleFlow) and isinstance(flow, VolumeShockWhaleProvider)
    expected = volume_shock_scores(frame)
    pd.testing.assert_series_equal(_score_series(frame, 168, 2, 6, 48).dropna(), expected)
    assert flow.signal("X", expected.index[-1].tz_localize("UTC")) == expected.iloc[-1]
    broken = frame.drop(idx[-3])
    assert VolumeShockWhaleFlow({"X": broken}).signal("X", idx[-1].floor("h") + pd.Timedelta("1h")) is None
    duplicate = pd.concat([frame, frame.iloc[-1:]])
    pd.testing.assert_series_equal(volume_shock_scores(duplicate), expected)


@pytest.mark.parametrize("value", [True, 1.5, "2", 0])
def test_htf_rejects_invalid_min_bars(value):
    with pytest.raises(ValueError):
        compute_htf_context(pd.DataFrame(), "2026-01-01", required=("1h",), min_bars=value)


def test_empty_htf_and_fetch_isolation(tmp_path):
    with pytest.raises(ValueError):
        compute_htf_context(pd.DataFrame(), "2026-01-01", required=())
    repo = tmp_path / "repo"
    repo.mkdir()
    for path in (repo, repo / "reports", repo / "config", repo / "core", repo / "scripts"):
        with pytest.raises(SystemExit):
            ensure_isolated(str(path), str(repo))
    assert ensure_isolated(str(tmp_path / "external"), str(repo))
    with pytest.raises(ValueError):
        file_name("../escape")
