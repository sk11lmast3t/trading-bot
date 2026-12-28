"""D09 linear-contract return invariants and cost attribution."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from core.replay_accounting import OpenPosition, account_snapshot, funding_cost, unrealized_pnl
from core.trend_sr_prob import Costs, linear_gross_return, net_return, run_portfolio
from scripts.research_trend_sr_leverage import trade_detail


@pytest.mark.parametrize("side,exit_price,expected", [
    (1, 110.0, 0.10), (1, 90.0, -0.10),
    (-1, 90.0, 0.10), (-1, 110.0, -0.10),
    (1, 100.0, 0.0), (-1, 100.0, 0.0),
])
def test_linear_price_invariants(side, exit_price, expected):
    costs = Costs(fee=0.0, slippage=0.0)
    parts = [(1.0, exit_price, "TP")]
    assert linear_gross_return(side, 100.0, exit_price) == pytest.approx(expected)
    assert net_return(side, 100.0, parts, costs) == pytest.approx(expected)
    bars = {"high": np.array([max(100.0, exit_price)]),
            "low": np.array([min(100.0, exit_price)])}
    trade = {"side": side, "e5": 0, "k_fixed": 0, "entry_open": 100.0,
             "stop_frac": 0.02, "parts_fixed": parts}
    assert trade_detail(trade, "fixed", bars, costs)["move"] == pytest.approx(expected)


@pytest.mark.parametrize("side,entry,exit_price,gross", [
    (1, 100.1, 110.0, 9.9),
    (-1, 99.9, 90.0, 9.9),
])
def test_entry_slippage_and_both_fees(side, entry, exit_price, gross):
    costs = Costs(fee=0.001, slippage=0.001)
    expected = gross / entry - 2 * 0.001
    assert net_return(side, 100.0, [(1.0, exit_price, "TP")], costs) == pytest.approx(expected)


@pytest.mark.parametrize("side,stop,entry,filled_stop", [
    (1, 98.0, 100.1, 98.0 * 0.999),
    (-1, 102.0, 99.9, 102.0 * 1.001),
])
def test_stop_fill_is_not_slipped_twice(side, stop, entry, filled_stop):
    costs = Costs(fee=0.001, slippage=0.001)
    # The simulator supplies the already slipped stop fill.
    expected = side * (filled_stop - entry) / entry - 0.002
    assert net_return(side, 100.0, [(1.0, filled_stop, "STOP")], costs) == pytest.approx(expected)


@pytest.mark.parametrize("side,entry,reference,filled", [
    (1, 100.1, 105.0, 105.0 * 0.999),
    (-1, 99.9, 95.0, 95.0 * 1.001),
])
def test_time_exit_slippage_once(side, entry, reference, filled):
    costs = Costs(fee=0.001, slippage=0.001)
    expected = side * (filled - entry) / entry - 0.002
    assert net_return(side, 100.0, [(1.0, reference, "TIME")], costs) == pytest.approx(expected)


@pytest.mark.parametrize("side,parts,expected", [
    (1, [(0.4, 110.0, "TP"), (0.6, 95.0, "STOP")], 0.01 - 0.002),
    (-1, [(0.4, 90.0, "TP"), (0.6, 105.0, "STOP")], 0.01 - 0.002),
])
def test_partial_exits_weight_returns_and_fees(side, parts, expected):
    assert net_return(side, 100.0, parts, Costs(fee=0.001, slippage=0.0)) == pytest.approx(expected)


@pytest.mark.parametrize("side,mark,price_pnl,funding", [
    (1, 110.0, 20.0, 0.1), (-1, 90.0, 20.0, -0.1),
    (1, 90.0, -20.0, 0.1), (-1, 110.0, -20.0, -0.1),
])
def test_funding_and_marked_equity(side, mark, price_pnl, funding):
    start = pd.Timestamp(2026, 1, 1)
    position = OpenPosition("X", side, 100.0, 2.0, 10.0, 20.0,
                            entry_time=start, entry_fee=0.2, entry_slippage=0.1)
    assert unrealized_pnl(100.0, 2.0, side, mark) == pytest.approx(price_pnl)
    assert funding_cost(side, 200.0, 0.001, 240) == pytest.approx(funding)
    snapshot = account_snapshot(1000.0, [position], {"X": mark}, funding_rate=0.001,
                                asof=start + timedelta(minutes=240))
    assert snapshot.accrued_funding == pytest.approx(funding)
    assert snapshot.equity == pytest.approx(1000 + price_pnl - 0.3 - funding)


def test_closed_portfolio_equity_uses_correct_short_return():
    start = pd.Timestamp(2026, 1, 1)
    costs = Costs(fee=0.0, slippage=0.0)
    samples = []
    for i, (side, exit_price) in enumerate(((1, 110.0), (-1, 90.0))):
        entry_time = start + timedelta(hours=2 * i)
        ret = net_return(side, 100.0, [(1.0, exit_price, "TP")], costs)
        samples.append(dict(symbol=str(i), side=side, entry_time=entry_time,
                            exit_time_fixed=entry_time + timedelta(hours=1),
                            ret_fixed=ret, p=0.8, ev=1.0, align1=1, stop_frac=0.02))
    result = run_portfolio(samples, variant="fixed", costs=costs)
    assert [t["notional"] for t in result["trades"]] == pytest.approx([40.0, 41.6])
    assert [t["pnl"] for t in result["trades"]] == pytest.approx([4.0, 4.16])
    assert result["end_equity"] == pytest.approx(108.16)
    assert result["end_equity"] == pytest.approx(100.0 + sum(t["pnl"] for t in result["trades"]))


@pytest.mark.parametrize("side,stop,bar_open,bar_high,bar_low,expected_fill", [
    (1, 98.0, 97.0, 99.0, 96.0, 97.0 * 0.999),
    (-1, 102.0, 103.0, 104.0, 101.0, 103.0 * 1.001),
])
def test_simulated_gap_stop_charges_slippage_once(side, stop, bar_open, bar_high, bar_low, expected_fill):
    from core.trend_sr_prob import sim_fixed

    costs = Costs(fee=0.001, slippage=0.001)
    opens, highs, lows, closes = (np.array([x]) for x in (bar_open, bar_high, bar_low, bar_open))
    _, parts = sim_fixed(side, opens, highs, lows, closes, 0, stop, 150.0 if side == 1 else 50.0, 1, costs)
    assert parts[0][2] == "STOP"
    assert parts[0][1] == pytest.approx(expected_fill)
    entry = 100.0 * (1 + side * 0.001)
    expected = side * (expected_fill - entry) / entry - 0.002
    assert net_return(side, 100.0, parts, costs) == pytest.approx(expected)
