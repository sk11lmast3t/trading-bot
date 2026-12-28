"""D08 isolated-margin liquidation estimates and paper sizing."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from config.settings import BotConfig
from core.exchange import PaperExchange
from core.strategies import Signal, TradeSetup
from core.trend_sr_sizing import (
    SizingParams, estimated_liquidation_price, liquidation_cost_rates,
    liquidation_distance, max_leverage_for_stop, plan_entry, size_trade,
)

P = SizingParams(maintenance=0.02)
C = dict(entry_cost_rate=0.001, exit_cost_rate=0.002, funding_cost_rate=0.003)


@pytest.mark.parametrize("side,expected", [(1, 92.43353783231085), (-1, 107.24070450097847)])
def test_isolated_boundary_matches_margin_balance(side, expected):
    price = estimated_liquidation_price(100.0, 2.0, side, 10.0, P, **C)
    assert price == pytest.approx(expected)
    # Per unit: $10 initial margin, $0.10 entry and $0.30 funding;
    # maintenance plus closing costs are 2.2% of the mark.
    assert 10.0 - 0.10 - 0.30 + side * (price - 100.0) == pytest.approx(0.022 * price)


@pytest.mark.parametrize("side,leverage,maintenance,expected", [
    (1, 10.0, 0.01, 9.09090909090909),
    (-1, 10.0, 0.01, 8.91089108910891),
    (1, 5.0, 0.02, 18.36734693877551),
    (-1, 5.0, 0.02, 17.64705882352941),
])
def test_direction_leverage_and_maintenance(side, leverage, maintenance, expected):
    d = liquidation_distance(leverage, replace(P, maintenance=maintenance), side=side,
                             entry_cost_rate=0.0, exit_cost_rate=0.0, funding_cost_rate=0.0)
    assert 100 * d == pytest.approx(expected)


@pytest.mark.parametrize("side,expected", [(1, 17.862246356101743), (-1, 17.538936438894346)])
def test_cost_aware_leverage_cap(side, expected):
    costs = dict(entry_cost_rate=0.001, exit_cost_rate=0.002, funding_cost_rate=0.0005)
    prm = SizingParams()
    cap = max_leverage_for_stop(0.04, prm, side=side, **costs)
    assert cap == pytest.approx(expected)
    distance = liquidation_distance(cap, prm, side=side, **costs)
    assert distance == pytest.approx(0.043)
    plan = size_trade(100, 0.9, 1.0, 0.04, 0.0026, 0.4, prm, side=side, **costs)
    assert plan["leverage"] == pytest.approx(expected)
    assert plan["notional"] <= 40.0


def test_costs_reduce_distance_without_double_charging():
    base = dict(side=-1, entry_cost_rate=0.0, exit_cost_rate=0.0, funding_cost_rate=0.0)
    before = liquidation_distance(10, P, **base)
    after = liquidation_distance(10, P, side=-1, **C)
    assert before == pytest.approx(0.08 / 1.02)
    assert after == pytest.approx(0.074 / 1.022)
    assert after < before


@pytest.mark.parametrize("overrides", [
    {"side": 0}, {"side": True}, {"margin_mode": "cross"},
    {"entry_cost_rate": None}, {"exit_cost_rate": None}, {"funding_cost_rate": None},
    {"entry_cost_rate": -0.001}, {"exit_cost_rate": float("nan")},
    {"funding_cost_rate": float("inf")},
])
def test_invalid_or_missing_inputs_rejected(overrides):
    kwargs = dict(side=1, **C)
    kwargs.update(overrides)
    with pytest.raises(ValueError):
        estimated_liquidation_price(100, 1, leverage=10, prm=P, **kwargs)


@pytest.mark.parametrize("entry,quantity,leverage", [
    (0, 1, 10), (-1, 1, 10), (100, 0, 10), (100, -1, 10),
    (100, 1, 0), (100, 1, -2), (100, 1, 0.5), (100, 1, float("nan")),
])
def test_invalid_position_rejected(entry, quantity, leverage):
    with pytest.raises(ValueError):
        estimated_liquidation_price(entry, quantity, 1, leverage, P, **C)


def test_missing_maintenance_and_unsafe_boundary():
    with pytest.raises(ValueError):
        estimated_liquidation_price(100, 1, 1, 10, replace(P, maintenance=None), **C)
    with pytest.raises(ValueError):
        estimated_liquidation_price(100, 1, 1, 100, P, **C)
    assert size_trade(100, 0.8, 1, 0.02, 0.002, 0.4)["notional"] == 0


def test_paper_costs_and_exchange_use_same_boundary():
    cfg = BotConfig()
    cfg.trend_sr_sizing.enabled = True
    cfg.backtest.funding_rate = 0.001
    cfg.risk.max_hold_time_minutes = 240
    costs = liquidation_cost_rates(cfg)
    assert costs["entry_cost_rate"] == pytest.approx(0.0011)
    assert costs["exit_cost_rate"] == pytest.approx(0.0011)
    assert costs["funding_cost_rate"] == pytest.approx(0.0005)
    ex = PaperExchange.__new__(PaperExchange)
    ex.config = cfg
    ex.positions = {"X": {"entryPrice": 100, "contracts": 2, "leverage": 10, "side": "short"}}
    filled_costs = liquidation_cost_rates(cfg, entry_fill=True)
    assert filled_costs["entry_cost_rate"] == pytest.approx(cfg.backtest.taker_fee)
    assert filled_costs["exit_cost_rate"] == pytest.approx(costs["exit_cost_rate"])
    expected = estimated_liquidation_price(100, 2, -1, 10, SizingParams.from_config(cfg), **filled_costs)
    assert ex.liquidation_price("X") == pytest.approx(expected)
    ex.positions["X"]["marginMode"] = "cross"
    with pytest.raises(ValueError, match="Invalid paper liquidation"):
        ex.liquidation_price("X")


def test_plan_rejects_missing_costs_and_hold_side():
    cfg = BotConfig()
    rm = SimpleNamespace(current_equity=lambda: 100, stop_costs_per_unit=lambda e, s: 0.2)
    cfg.backtest.taker_fee = None
    assert not plan_entry(cfg, rm, TradeSetup(Signal.LONG, 100, 98, 106, 0.8, "trend"))["allowed"]
    cfg.backtest.taker_fee = 0.0006
    assert not plan_entry(cfg, rm, TradeSetup(Signal.HOLD, 100, 98, 106, 0.8, "trend"))["allowed"]


def test_research_liquidation_does_not_charge_entry_slippage_twice():
    from core.trend_sr_prob import Costs
    from scripts.research_trend_sr_leverage import liquidated

    trade = {"side": -1, "e5": 0, "k_fixed": 0, "parts_fixed": [(1.0, 100.0, "TIME")]}
    costs = Costs(fee=0.001, slippage=0.001)
    # Entry is already a fill price. Boundary is 107.5342 with the entry fee
    # and closing costs; charging entry slippage again would trigger at 107.4364.
    assert not liquidated(trade, 100.0, {"high": [107.48], "low": [99.0]}, 10, 0.02, costs)
    assert liquidated(trade, 100.0, {"high": [107.60], "low": [99.0]}, 10, 0.02, costs)
