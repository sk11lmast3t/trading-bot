"""Integration tests for opt-in realistic replay accounting."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import replay_paper_exits as R  # noqa: E402
from core.replay_accounting import ReplayAccountingConfig  # noqa: E402
from core.replay_accounting import liquidation_price  # noqa: E402

T0 = pd.Timestamp("2026-03-01 01:00")


def args_ns(**kw):
    d = dict(capital=50.0, maker=0.0002, taker=0.0005, slippage=0.0003, hold_minutes=525600.0,
             early_exit_r=1.0, stagnation_hours=6.0, stagnation_band_r=0.25)
    d.update(kw)
    return type("A", (), d)()


def flat_frame(n, price=100.0, start="2026-03-01 00:00"):
    idx = pd.date_range(start, periods=n, freq="5min")
    return pd.DataFrame({"open": price, "high": price * 1.0005, "low": price * 0.9995,
                         "close": price, "volume": 1.0}, index=idx)


def _replay_args(*extra):
    base = ["replay", "--data", "replay_data_not_read", "--symbols", "AAA", "--model", "m.json",
            "--start", "2026-01-01", "--end", "2026-02-01", "--out", "out_not_written"]
    return R.parser().parse_args(base + list(extra))


def test_parser_and_config_defaults_stay_legacy():
    cfg = R.build_config(_replay_args())
    acct = cfg.replay_accounting
    assert acct == ReplayAccountingConfig() and not acct.active
    assert cfg.backtest.funding_rate == 0.0
    cfg2 = R.build_config(_replay_args("--realistic-accounting", "--funding-rate", "0.001",
                                       "--funding-mode", "cost", "--maintenance-margin", "0.02"))
    acct2 = cfg2.replay_accounting
    assert acct2.active and acct2.use_unrealized_equity and acct2.simulate_liquidation
    assert acct2.funding_rate == pytest.approx(0.001) and acct2.funding_mode == "cost"
    assert acct2.maintenance_rate == pytest.approx(0.02)
    # Funding is applied to replay PnL/equity, never to the paper risk-cost estimate.
    assert cfg2.backtest.funding_rate == 0.0
    with pytest.raises(ValueError):
        ReplayAccountingConfig(funding_mode="bogus")
    with pytest.raises(ValueError):
        ReplayAccountingConfig(maintenance_rate=1.0)


def test_funding_is_prorated_and_signed_by_side():
    df = flat_frame(60)
    cfg = R.build_config(args_ns(early_exit_r=0.0, stagnation_hours=0.0, hold_minutes=60.0))
    rep = R.ExitReplayer(cfg)
    base_long = rep.run_unit_trade("X/USDT", df, 1, 100.0, 98.0, 105.0, T0)
    base_short = rep.run_unit_trade("X/USDT", df, -1, 100.0, 102.0, 95.0, T0)
    assert base_long["status"] == "closed" and base_short["status"] == "closed"
    assert "funding_unit" not in base_long                 # legacy default output unchanged
    fund_long = rep.run_unit_trade("X/USDT", df, 1, 100.0, 98.0, 105.0, T0,
                                   funding_rate=0.001, funding_mode="signed")
    fund_short = rep.run_unit_trade("X/USDT", df, -1, 100.0, 102.0, 95.0, T0,
                                    funding_rate=0.001, funding_mode="signed")
    expected = 100.0 * 0.001 * base_long["hold_min"] / 480.0
    assert fund_long["hold_min"] == base_long["hold_min"]
    assert fund_long["funding_unit"] == pytest.approx(expected)
    assert fund_short["funding_unit"] == pytest.approx(-expected)
    assert fund_long["pnl_unit"] == pytest.approx(base_long["pnl_unit"] - expected)
    assert fund_short["pnl_unit"] == pytest.approx(base_short["pnl_unit"] + expected)
    assert fund_long["r"] < base_long["r"] and fund_short["r"] > base_short["r"]
    cost_short = rep.run_unit_trade("X/USDT", df, -1, 100.0, 102.0, 95.0, T0,
                                    funding_rate=0.001, funding_mode="cost")
    assert cost_short["funding_unit"] == pytest.approx(expected)


def test_liquidation_gap_open_intrabar_and_side_handling():
    cfg = R.build_config(args_ns(early_exit_r=0.0, stagnation_hours=0.0))
    rep = R.ExitReplayer(cfg)
    hit = T0 + pd.Timedelta("20min")
    cost = cfg.backtest.taker_fee + cfg.backtest.slippage
    boundary = liquidation_price(100, 1, 10, .01, entry_cost_rate=cost, exit_cost_rate=cost)

    gap = flat_frame(60)
    gap.loc[gap.index >= hit, ["open", "high", "low", "close"]] = [90.0, 90.5, 89.5, 90.0]
    lg = rep.run_unit_trade("X/USDT", gap, 1, 100.0, 1.0, 200.0, T0,
                            leverage=10.0, maintenance_rate=0.01)
    assert lg["reason"] == "LIQUIDATION" and lg["liquidated"] is True
    assert lg["exit_price"] == pytest.approx(90.0) and lg["liquidation_price"] == pytest.approx(boundary)
    # Isolated margin per unit is entry / leverage = 10; gap loss is capped there.
    assert lg["pnl_unit"] == pytest.approx(-10.0)
    assert lg["r"] < 0

    intrabar = flat_frame(60)
    intrabar.loc[hit, ["open", "high", "low", "close"]] = [100.0, 100.2, 90.0, 95.0]
    # Stop 90.5 lies beyond the 91.0 liquidation level, so liquidation comes first.
    li = rep.run_unit_trade("X/USDT", intrabar, 1, 100.0, 90.5, 115.0, T0,
                            leverage=10.0, maintenance_rate=0.01)
    assert li["reason"] == "LIQUIDATION" and li["liquidated"] is True
    assert li["exit_price"] == pytest.approx(boundary)
    assert -10.0 < li["pnl_unit"] < -9.0          # filled at liq level + costs, not capped
    # The same bar touches both levels. Intrabar order is unknown.
    protected = flat_frame(60)
    protected.loc[hit, ["open", "high", "low", "close"]] = [100.0, 100.2, 89.0, 95.0]
    ps = rep.run_unit_trade("X/USDT", protected, 1, 100.0, 95.0, 115.0, T0,
                            leverage=10.0, maintenance_rate=0.01)
    assert ps["reason"] == "LIQUIDATION" and ps.get("liquidated") is True

    short_gap = flat_frame(60)
    short_gap.loc[short_gap.index >= hit, ["open", "high", "low", "close"]] = [115.0, 116.0, 114.0, 115.0]
    sg = rep.run_unit_trade("X/USDT", short_gap, -1, 100.0, 200.0, 50.0, T0,
                            leverage=10.0, maintenance_rate=0.01)
    assert sg["reason"] == "LIQUIDATION" and sg["exit_price"] == pytest.approx(115.0)
    assert sg["pnl_unit"] == pytest.approx(-10.0)

    legacy = rep.run_unit_trade("X/USDT", intrabar, 1, 100.0, 90.5, 115.0, T0)
    assert legacy["reason"] != "LIQUIDATION"      # liquidation stays opt-in


def _unit_closed(exit_time, pnl_unit=0.0, r=0.0):
    return {"status": "closed", "exit_time": pd.Timestamp(exit_time), "reason": "EARLY PROFIT EXIT",
            "exit_price": 100.0, "pnl_unit": pnl_unit, "r": r, "fees_unit": 0.1,
            "slippage_unit": 0.05, "hold_min": 60.0}


class _StubReplayer:
    def __init__(self, results):
        self.results = results

    def run_unit_trade(self, sym, df, side, entry, stop, target, t0):
        return self.results[(sym, t0)]


def _sample(sym, t):
    return {"symbol": sym, "decision_time": pd.Timestamp(t), "side": 1,
            "entry_ref_1h": 100.0, "entry_open": 100.0, "stop": 98.0, "target": 105.0}


def test_unrealized_equity_sizes_against_marked_open_positions():
    from core.trend_sr_prob import Params
    t1, t2 = pd.Timestamp("2026-03-02 01:00"), pd.Timestamp("2026-03-02 02:00")
    idx = pd.date_range("2026-03-02 00:00", "2026-03-02 05:00", freq="5min", inclusive="left")
    frame = pd.DataFrame({"close": 100.0}, index=idx)
    frame.loc[t2 - pd.Timedelta("5min"), "close"] = 110.0   # last completed bar at t2
    frames = {"A/USDT": frame, "B/USDT": frame}
    samples = [_sample("A/USDT", t1), _sample("B/USDT", t2)]
    res = {("A/USDT", t1): _unit_closed(t2 + pd.Timedelta("2h")),
           ("B/USDT", t2): _unit_closed(t2 + pd.Timedelta("3h"), 0.1, 0.5)}
    stub = _StubReplayer(res)

    legacy_cfg = R.build_config(args_ns())
    legacy_trades, _ = R.portfolio_replay(samples, lambda s, i: True, lambda s, i: 0.7,
                                          frames, legacy_cfg, stub, {}, 50.0, Params(), "legacy")
    assert len(legacy_trades) == 2
    assert legacy_trades[1]["equity_at_entry"] == pytest.approx(50.0)

    mtm_cfg = R.build_config(args_ns(unrealized_equity=True))
    mtm_trades, skips = R.portfolio_replay(samples, lambda s, i: True, lambda s, i: 0.7,
                                           frames, mtm_cfg, stub, {}, 50.0, Params(), "mtm")
    assert len(mtm_trades) == 2 and "unpriced_open_position" not in skips
    first = mtm_trades[0]
    # A: qty = notional/entry = 20/100 = 0.2; marked +10 -> +2 unrealized, minus
    # entry costs 0.2 * 100 * (0.0005 + 0.0003) = 0.016, no funding.
    expected_qty = first["notional"] / 100.0
    expected_equity = 50.0 + 10.0 * expected_qty - 100.0 * expected_qty * (0.0005 + 0.0003)
    assert mtm_trades[1]["equity_at_entry"] == pytest.approx(expected_equity)
    assert mtm_trades[1]["equity_at_entry"] > 50.0
    assert "funding" in mtm_trades[0] and mtm_trades[0]["liquidated"] is False

    # Missing mark on an open position fails closed instead of using a stale price.
    unpriced_frames = {"A/USDT": pd.DataFrame(), "B/USDT": frame}
    unpriced_trades, unpriced_skips = R.portfolio_replay(
        samples, lambda s, i: True, lambda s, i: 0.7, unpriced_frames, mtm_cfg, stub, {}, 50.0,
        Params(), "mtm")
    assert len(unpriced_trades) == 1 and unpriced_skips.get("unpriced_open_position") == 1


def test_summary_reports_funding_and_liquidations_when_present():
    trades = [{"status": "closed", "exit_time": pd.Timestamp("2026-03-02 03:00"), "pnl": 1.0,
               "r": 0.5, "fees": 0.1, "slippage": 0.05, "symbol": "A", "exit_reason": "LIQUIDATION",
               "hold_min": 60.0, "funding": 0.2, "liquidated": True}]
    s = R.summarize(trades, 50.0, {}, 1, "x")
    assert s["funding_net"] == pytest.approx(0.2) and s["liquidated_count"] == 1
    legacy = [{"status": "closed", "exit_time": pd.Timestamp("2026-03-02 03:00"), "pnl": 1.0,
               "r": 0.5, "fees": 0.1, "slippage": 0.05, "symbol": "A",
               "exit_reason": "EARLY PROFIT EXIT", "hold_min": 60.0}]
    assert "funding_net" not in R.summarize(legacy, 50.0, {}, 1, "x")


def test_nondefault_margin_caps_replay_plan_and_reports_rejection(monkeypatch):
    from core.trend_sr_prob import Params
    cfg = R.build_config(_replay_args("--simulate-liquidation", "--maintenance-margin", "0.02",
                                      "--liquidation-buffer", "0.01"))
    assert cfg.adaptive_leverage.maintenance_margin_rate == .02
    assert cfg.trend_sr_sizing.liquidation_buffer == .01
    monkeypatch.setattr(R, "plan_entry", lambda *args: {
        "allowed": True, "leverage": 20., "notional": 10., "margin": .5,
        "quantity": .1, "risk_frac": .01, "planned_stop_risk": .5})
    seen = []
    class Replayer:
        def run_unit_trade(self, *args, **kwargs):
            seen.append(kwargs)
            return _unit_closed(T0 + pd.Timedelta("10min"))
    sample = _sample("X", T0)
    trades, skips = R.portfolio_replay([sample], lambda s, i: True, lambda s, i: .7,
                                      {"X": flat_frame(30)}, cfg, Replayer(), {}, 50., Params(), "x")
    assert not skips and len(trades) == 1 and seen[0]["maintenance_rate"] == .02
    price = liquidation_price(100., 1, trades[0]["leverage"], .02,
                              entry_cost_rate=cfg.backtest.taker_fee + cfg.backtest.slippage,
                              exit_cost_rate=cfg.backtest.taker_fee + cfg.backtest.slippage)
    assert (sample["stop"] - price) / 100 >= .01 - 1e-12
    bad = {**sample, "stop": .01}
    trades, skips = R.portfolio_replay([bad], lambda s, i: True, lambda s, i: .7,
                                      {"X": flat_frame(30)}, cfg, Replayer(), {}, 50., Params(), "x")
    assert not trades and skips["liquidation_distance"] == 1
