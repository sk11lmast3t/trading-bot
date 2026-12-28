"""Pytest coverage for the pure realistic replay accounting helpers."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from core.replay_accounting import (
    OpenPosition, account_snapshot, funding_cost, liquidation_breach,
    liquidation_distance, liquidation_price, mark_price_at, unrealized_pnl,
)


def test_liquidation_distance_price_and_validation():
    assert liquidation_distance(10, 0.01) == pytest.approx(0.09 / 0.99)
    assert liquidation_price(100.0, 1, 10, 0.01) == pytest.approx(100 * (1 - .09 / .99))
    assert liquidation_price(100.0, -1, 10, 0.01) == pytest.approx(100 * (1 + .09 / 1.01))
    with pytest.raises(ValueError):
        liquidation_distance(100, 0.01)             # no room beyond maintenance
    with pytest.raises(ValueError):
        liquidation_price(100.0, 2, 10)
    with pytest.raises(ValueError):
        liquidation_price(-1.0, 1, 10)


def test_liquidation_breach_prefers_gap_open_and_handles_both_sides():
    assert liquidation_breach(100.0, 101.0, 95.0, 1, 91.0) == (False, None, "")
    assert liquidation_breach(90.0, 90.5, 89.0, 1, 91.0) == (True, 90.0, "gap_open")
    assert liquidation_breach(95.0, 96.0, 90.0, 1, 91.0) == (True, 91.0, "intrabar")
    assert liquidation_breach(105.0, 110.0, 104.0, -1, 109.0) == (True, 109.0, "intrabar")
    assert liquidation_breach(110.0, 112.0, 108.0, -1, 109.0) == (True, 110.0, "gap_open")
    assert liquidation_breach(100.0, 102.0, 99.0, -1, 109.0) == (False, None, "")


def test_funding_signed_cost_and_none_modes():
    # 0.1% per 8h on $10,000 notional for 4h = $5.
    assert funding_cost(1, 10_000, 0.001, 240, "signed") == pytest.approx(5.0)
    assert funding_cost(-1, 10_000, 0.001, 240, "signed") == pytest.approx(-5.0)
    assert funding_cost(1, 10_000, -0.001, 240, "signed") == pytest.approx(-5.0)
    assert funding_cost(-1, 10_000, 0.001, 240, "cost") == pytest.approx(5.0)
    assert funding_cost(1, 10_000, 0.001, 240, "none") == 0.0
    assert funding_cost(1, 10_000, 0.001, 0, "signed") == 0.0
    assert funding_cost(1, 10_000, 0.001, 480, "signed", period_minutes=480) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        funding_cost(1, 10_000, 0.001, 240, "bogus")
    with pytest.raises(ValueError):
        funding_cost(1, -1, 0.001, 240, "signed")


def test_unrealized_pnl_long_and_short():
    assert unrealized_pnl(100.0, 2.0, 1, 105.0) == pytest.approx(10.0)
    assert unrealized_pnl(100.0, 2.0, -1, 105.0) == pytest.approx(-10.0)
    assert unrealized_pnl(100.0, 2.0, 1, 95.0) == pytest.approx(-10.0)
    with pytest.raises(ValueError):
        unrealized_pnl(0.0, 2.0, 1, 105.0)


def test_mark_price_at_uses_only_completed_bars():
    idx = pd.date_range("2026-01-01 00:00", periods=4, freq="5min")
    frame = pd.DataFrame({"close": [100.0, 101.0, 102.0, 999.0]}, index=idx)
    # asof 00:10: bars opening at 00:00 and 00:05 have closed; 00:10 has not.
    assert mark_price_at(frame, "2026-01-01 00:10") == 101.0
    assert mark_price_at(frame, "2026-01-01 00:09") == 100.0
    assert mark_price_at(frame, "2025-12-31 23:55") is None
    bad = frame.copy()
    bad.iloc[-1, 0] = float("nan")
    assert mark_price_at(bad, "2026-01-01 00:20") is None
    assert mark_price_at(pd.DataFrame(), "2026-01-01 00:10") is None
    tz = frame.copy()
    tz.index = tz.index.tz_localize("UTC")
    assert mark_price_at(tz, "2026-01-01 00:10") == 101.0


def test_account_snapshot_tracks_unrealized_margin_entry_costs_and_funding():
    t0 = pd.Timestamp("2026-01-01 00:00")
    long = OpenPosition("AAA/USDT", 1, 100.0, 2.0, 10.0, 20.0, entry_time=t0,
                        entry_fee=0.1, entry_slippage=0.06)
    short = OpenPosition("BBB/USDT", -1, 50.0, 1.0, 5.0, 10.0, entry_time=t0,
                         entry_fee=0.02, entry_slippage=0.01)
    snap = account_snapshot(1000.0, [long, short], {"AAA/USDT": 110.0, "BBB/USDT": 45.0},
                            funding_rate=0.001, funding_mode="signed",
                            asof=t0 + pd.Timedelta("4h"))
    assert snap.unrealized_pnl == pytest.approx(20.0 + 5.0)
    # long pays 200 * 0.001 * 4/8 = 0.10; short receives 50 * 0.001 * 4/8 = 0.025
    assert snap.accrued_funding == pytest.approx(0.075)
    assert snap.entry_costs == pytest.approx(0.19)
    # 1000 realized + 25 price PnL - 0.19 entry costs - 0.075 net funding
    assert snap.equity == pytest.approx(1024.735)
    assert snap.used_margin == pytest.approx(30.0)
    assert snap.available_margin == pytest.approx(994.735)
    assert snap.gross_exposure == pytest.approx(2 * 110.0 + 1 * 45.0)
    assert snap.unpriced_symbols == ()
    # Conservative cost mode charges the short instead of paying it.
    cost = account_snapshot(1000.0, [long, short], {"AAA/USDT": 110.0, "BBB/USDT": 45.0},
                            funding_rate=0.001, funding_mode="cost", asof=t0 + pd.Timedelta("4h"))
    assert cost.accrued_funding == pytest.approx(0.125)


def test_account_snapshot_flags_missing_marks_and_validates():
    t0 = pd.Timestamp("2026-01-01 00:00")
    pos = OpenPosition("AAA/USDT", 1, 100.0, 1.0, 5.0, 20.0, entry_time=t0)
    snap = account_snapshot(100.0, [pos], {}, asof=t0)
    assert snap.unpriced_symbols == ("AAA/USDT",)
    assert snap.unrealized_pnl == 0.0 and snap.equity == pytest.approx(100.0)
    assert account_snapshot(100.0, [pos], {"AAA/USDT": None}, asof=t0).unpriced_symbols == ("AAA/USDT",)
    with pytest.raises(ValueError):
        account_snapshot(100.0, [pos, pos], {"AAA/USDT": 100.0})
    with pytest.raises(ValueError):
        OpenPosition("X", 0, 100.0, 1.0, 5.0, 20.0)
    with pytest.raises(ValueError):
        account_snapshot(float("nan"), [pos], {"AAA/USDT": 100.0})
    assert math.isfinite(snap.equity)
