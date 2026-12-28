from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from core.market_flow import MarketFlowProvider, Observation
from core.research_provenance import research_identity
from core.trend_sr_prob import Costs, Params, run_portfolio
from evolve.ledger import append_entry, reserve_holdout


def observations():
    t = pd.Timestamp("2026-01-01 12:00")
    return t, [
        Observation("X", t, "exchange trades", "trades",
                    dict(buy_usd=80, sell_usd=20, largest_trade_usd=30,
                         period_usd=100, impact_bps=2), "observed"),
        Observation("X", t, "exchange book", "book",
                    dict(bid_depth_usd=75, ask_depth_usd=25), "observed"),
        Observation("X", t, "chain", "transfer", dict(usd=2e6), "observed",
                    ("No position direction is visible",)),
    ]


def test_flow_requires_fresh_matching_executions_and_depth():
    t, obs = observations()
    provider = MarketFlowProvider(obs, absolute_threshold_usd=20)
    assert provider.signal_detail("X", t).value == pytest.approx(0.55)
    assert provider.signal_detail("Y", t).value is None
    assert provider.signal_detail("X", t - pd.Timedelta(seconds=1)).value is None
    assert provider.signal_detail("X", t + pd.Timedelta(minutes=6)).value is None
    assert MarketFlowProvider(obs[2:]).signal_detail("X", t).value is None
    assert MarketFlowProvider(obs, absolute_threshold_usd=2e6).signal_detail("X", t).value is None
    conflicting = [obs[0], replace(obs[1], values=dict(bid_depth_usd=25, ask_depth_usd=75))]
    assert MarketFlowProvider(conflicting).signal_detail("X", t).value is None


def test_open_loss_halts_new_portfolio_entries():
    t = pd.Timestamp("2026-01-01")
    frames = {"X": pd.DataFrame({"close": [70.0]}, index=[t])}
    first = dict(symbol="X", side=1, entry_time=t, exit_time_fixed=t + pd.Timedelta(hours=2),
                 entry_open=100.0, ret_fixed=-0.3, p=0.9, ev=1, align1=1, stop_frac=0.02)
    second = dict(first, symbol="Y", entry_time=t + pd.Timedelta(minutes=5))
    params = replace(Params(), drawdown_halt=0.05, notional_cap=0.4)
    result = run_portfolio([first, second], "fixed", params, Costs(0, 0), mark_frames=frames)
    assert len(result["trades"]) == 1
    assert result["halted"]
    assert result["skips"]["drawdown_halt"] == 1


def test_missing_open_mark_blocks_new_entry():
    t = pd.Timestamp("2026-01-01")
    a = dict(symbol="X", side=1, entry_time=t, exit_time_fixed=t + pd.Timedelta(hours=2),
             entry_open=100.0, ret_fixed=0.1, p=0.9, ev=1, align1=1, stop_frac=0.02)
    b = dict(a, symbol="Y", entry_time=t + pd.Timedelta(minutes=5))
    result = run_portfolio([a, b], "fixed", costs=Costs(0, 0))
    assert len(result["trades"]) == 1
    assert result["skips"]["unpriced_open_position"] == 1


def test_recovered_open_loss_still_latches_halt():
    t = pd.Timestamp("2026-01-01")
    frame = pd.DataFrame({"close": [70.0, 100.0, 100.0]},
                         index=pd.date_range(t, periods=3, freq="5min"))
    a = dict(symbol="X", side=1, entry_time=t, exit_time_fixed=t + pd.Timedelta(hours=2),
             entry_open=100.0, ret_fixed=0, p=0.9, ev=1, align1=1, stop_frac=0.02)
    b = dict(a, symbol="Y", entry_time=t + pd.Timedelta(minutes=15))
    result = run_portfolio([a, b], "fixed", replace(Params(), drawdown_halt=0.05),
                           Costs(0, 0), mark_frames={"X": frame})
    assert len(result["trades"]) == 1
    assert result["skips"]["drawdown_halt"] == 1


def test_holdout_reservation_is_single_attempt(tmp_path):
    path = tmp_path / "ledger.jsonl"
    candidate = append_entry(dict(event="candidate", name="example"), path)
    def reserve(_):
        try:
            reserve_holdout("example", dict(event="holdout_attempt", name="example"), candidate, path)
            return True
        except RuntimeError:
            return False
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(reserve, range(4))) == 1


def test_research_identity_requires_snapshot(tmp_path):
    class Split:
        snapshot = None
    source = tmp_path / "source.py"
    source.write_text("x = 1", encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot"):
        research_identity({"X": Split()}, Params(), Costs(), [source], seed=None, window=())
