"""Opt-in trend_sr_prob sizing (--trend-sr-sizing): pure rules, CLI gating, paper exchange, defaults."""
import random

import pytest

import main
from config.settings import BotConfig
from core.exchange import PaperExchange
from core.risk_manager import RiskManager
from core.strategies import Signal, TradeSetup
from core.trend_sr_sizing import (SizingParams, liquidation_distance, max_leverage_for_stop,
                                  plan_entry, size_trade)

PRM, COST = SizingParams(), 0.0026
LIQ = dict(side=1, entry_cost_rate=0.0, exit_cost_rate=0.0, funding_cost_rate=0.0)
ARGS = ["--parity", "--exchange", "kucoinfutures", "--strategy", "trend_sr_prob",
        "--timeframe", "5m", "--symbols", "ETH/USDT:USDT", "--disable-portfolio-profit-target"]


def _size(p, stop, cap=0.40, ev=0.5, equity=100.0, scales=False):
    return size_trade(equity, p, ev, stop, COST, cap, PRM, scales, **LIQ)


def test_no_edge_or_bad_input_is_rejected():
    assert _size(0.40, 0.02)["notional"] == 0.0
    assert _size(0.80, 0.02, ev=-0.1)["notional"] == 0.0
    assert _size(float("nan"), 0.02)["reason"] == "non_finite_input"
    assert _size(0.8, 0.0)["notional"] == 0.0


def test_leverage_and_risk_scale_with_probability():
    lo, hi = _size(0.65, 0.01), _size(0.70, 0.01)
    assert lo["leverage"] == pytest.approx(15.0) and hi["leverage"] == pytest.approx(20.0)
    assert lo["risk_frac"] == pytest.approx(0.075) and hi["risk_frac"] == pytest.approx(0.10)
    assert lo["leverage"] < _size(0.675, 0.01)["leverage"] < hi["leverage"]


def test_maintenance_one_percent_stop_cap_binds():
    assert max_leverage_for_stop(0.04, PRM, **LIQ) == pytest.approx(1 / 0.053)
    assert _size(0.80, 0.04)["leverage"] == pytest.approx(1 / 0.053)
    assert _size(0.80, 0.02)["leverage"] == pytest.approx(20.0)


def test_property_stop_inside_liquidation_and_risk_and_caps():
    rnd = random.Random(1)
    for _ in range(5000):
        p, stop = rnd.uniform(0.65, 0.95), rnd.uniform(0.006, 0.04)
        r = _size(p, stop)
        assert r["leverage"] >= PRM.lev_min
        assert stop + PRM.buffer <= liquidation_distance(r["leverage"], PRM, **LIQ) + 1e-12
        assert r["notional"] * (stop + COST) <= 100 * PRM.max_risk + 1e-9
        assert r["notional"] <= 40.0 * r["leverage"] + 1e-9  # 40% equity margin cap


def test_cap_scales_with_leverage_only_when_asked():
    plain, scaled = _size(0.75, 0.006), _size(0.75, 0.006, scales=True)
    assert plain["notional"] == pytest.approx(40.0) and scaled["notional"] > 100.0


@pytest.mark.parametrize("equity", [100.0, 1000.0])
def test_probability_sizing_margin_cap_scales_with_portfolio(equity):
    r = size_trade(equity, 0.75, 0.5, 0.006, COST, 0.40, PRM,
                   cap_scales_with_leverage=True, max_notional_frac=8.0, **LIQ)
    assert r["leverage"] == pytest.approx(20.0)
    assert r["margin"] <= equity * 0.40 + 1e-9


def test_default_is_off_everywhere():
    cfg = BotConfig()
    assert cfg.trend_sr_sizing.enabled is False
    assert main.build_config_from_args(["--parity", "--exchange", "kucoinfutures"],
                                       environ={}).trend_sr_sizing.enabled is False


def test_flag_gating_and_defaults():
    cfg = main.build_config_from_args(ARGS + ["--trend-sr-sizing"], environ={})
    assert cfg.trend_sr_sizing.enabled and cfg.risk.max_position_size_pct == pytest.approx(8.0)
    assert cfg.trend_sr_sizing.p_min == pytest.approx(0.65)
    assert cfg.trend_sr_sizing.p_full == pytest.approx(0.70)
    assert cfg.trend_sr_sizing.lev_min == pytest.approx(15.0)
    assert cfg.trend_sr_sizing.lev_max == pytest.approx(20.0)
    assert cfg.trend_sr_sizing.max_margin_allocation_pct == pytest.approx(0.40)
    assert main.effective_config_summary(cfg)["PAPER LEVERAGE MODE"] == (
        "probability-based 15x to 20x on accepted trend_sr_prob entries")
    cfg2 = main.build_config_from_args(ARGS + ["--trend-sr-sizing", "--max-position-notional-pct", "0.6"],
                                       environ={})
    assert cfg2.risk.max_position_size_pct == pytest.approx(0.60)
    bad = [["--strategy", "ema_rsi_atr"], ["--exchange", "kucoin"], ["--adaptive-leverage"],
           ["--scale-size-by-rr"]]
    for extra in bad:
        with pytest.raises(SystemExit):
            main.build_config_from_args(ARGS + extra + ["--trend-sr-sizing"], environ={})


def test_strategy_uses_explicit_model_path(monkeypatch):
    from core import trend_sr_live
    seen = []

    class StubStrategy:
        def __init__(self, config, model_path=None):
            seen.append((config.mode, model_path))

    monkeypatch.setattr(trend_sr_live, "TrendSrProbStrategy", StubStrategy)
    cfg = main.build_config_from_args(
        ARGS + ["--trend-sr-sizing", "--trend-sr-model-path", "models/session.json"],
        environ={})
    from core.strategies import get_strategy
    get_strategy(cfg)
    assert seen == [("paper", "models/session.json")]


def _exchange(cfg, balance=100.0):
    ex = PaperExchange.__new__(PaperExchange)
    ex.config, ex.exec_cfg, ex._balance, ex._balance_source = cfg, cfg.execution, balance, None
    ex.latency_ms, ex.base_slippage_pct, ex.partial_fill_chance, ex.reject_chance = 0, 0.0, 0.0, 0.0
    ex._requested_leverage, ex.positions, ex.orders, ex.trade_history, ex.order_id = {}, {}, {}, [], 0
    ex._market_metadata = {"ETH/USDT:USDT": {"limits": {}}}
    ex._market_metadata_error = None
    ex._simulate_latency = lambda: None
    ex._simulate_slippage = lambda price, side: price
    ex._simulate_outcome = lambda: None
    return ex


def _order(ex, lev, amount=0.02):
    return ex.create_market_order("ETH/USDT:USDT", "buy", amount, {"price": 1000.0, "leverage": lev})


def test_exchange_rejects_leverage_without_flag():
    cfg = BotConfig()
    cfg.risk.max_position_size_pct = 0.4
    assert _order(_exchange(cfg), 10.0)["status"] == "rejected"


def test_exchange_accepts_flagged_leverage_and_rejects_outside_range():
    cfg = main.build_config_from_args(ARGS + ["--trend-sr-sizing"], environ={})
    assert _order(_exchange(cfg), 15.0)["status"] != "rejected"
    assert _order(_exchange(cfg), 20.0)["status"] != "rejected"
    under = _order(_exchange(cfg), 14.9)
    assert under["status"] == "rejected"
    over = _order(_exchange(cfg), 20.1)
    assert over["status"] == "rejected" and "trend_sr_sizing range" in over["reject_reason"]
    assert _order(_exchange(cfg), 0.5)["status"] == "rejected"


def test_exchange_notional_cap_still_enforced_with_flag():
    cfg = main.build_config_from_args(ARGS + ["--trend-sr-sizing"], environ={})
    big = _order(_exchange(cfg), 20.0, amount=1.0)          # $1,000 > $800 (40% margin x 20)
    assert big["status"] == "rejected"


@pytest.mark.parametrize("equity", [100.0, 1000.0])
def test_exchange_scales_total_margin_cap_with_equity(equity):
    cfg = main.build_config_from_args(ARGS + ["--trend-sr-sizing"], environ={})
    ex = _exchange(cfg, balance=equity)
    allowed_notional = equity * 0.40 * 20.0
    allowed = ex.create_market_order("ETH/USDT:USDT", "buy", allowed_notional / 1000.0,
                                     {"price": 1000.0, "leverage": 20.0})
    assert allowed["status"] != "rejected"
    rejected = ex.create_market_order("ETH/USDT:USDT", "buy",
                                      allowed_notional / 1000.0 + 0.001,
                                      {"price": 1000.0, "leverage": 20.0})
    assert rejected["status"] == "rejected"


def _plan(p, entry, stop, target, side=Signal.LONG):
    cfg = main.build_config_from_args(ARGS + ["--trend-sr-sizing"], environ={})
    rm = RiskManager(cfg)
    return plan_entry(cfg, rm, TradeSetup(side, entry, stop, target, p, "trend_sr_prob")), cfg, rm


def test_plan_entry_matches_engine_stop_risk_budget_and_liquidation():
    plan, cfg, rm = _plan(0.75, 1000.0, 980.0, 1060.0)
    assert plan["allowed"] and plan["leverage"] == pytest.approx(20.0)
    assert plan["margin"] <= 40.0 + 1e-9
    assert plan["planned_stop_risk"] <= 10.0 + 1e-9             # paper opt-in 10% budget on $100
    assert plan["stop_frac"] + 0.003 <= plan["liquidation_distance"]
    ok, reason, total = rm.check_stop_loss_risk(1000.0, 980.0, plan["quantity"], "long")
    assert ok, reason
    assert total == pytest.approx(plan["planned_stop_risk"], rel=1e-6)   # plan and engine agree


def test_plan_entry_short_and_rejections():
    plan, *_ = _plan(0.70, 1000.0, 1025.0, 940.0, Signal.SHORT)
    assert plan["allowed"] and 15.0 <= plan["leverage"] <= 20.0
    assert not _plan(0.75, 1000.0, 1020.0, 1060.0)[0]["allowed"]      # stop on wrong side for a long
    assert not _plan(0.30, 1000.0, 980.0, 1060.0)[0]["allowed"]       # probability below p_min


# ---- end to end through process_symbol (same harness as the R:R sizing tests) ----------
import pandas as pd                                    # noqa: E402
from unittest.mock import MagicMock                    # noqa: E402

from tests.test_rr_position_sizing import make_bot     # noqa: E402


class TrendSetup:
    def __init__(self, p, stop=98.0, target=106.0):
        self.signal, self.entry_price, self.stop_loss, self.take_profit = Signal.LONG, 100.0, stop, target
        self.strategy_name, self.confidence = "trend_sr_prob", p


def _bot(p, enabled=True, stop=98.0, target=106.0):
    bot = make_bot(target, scaled=False, sized=0.1)
    bot.config.trend_sr_sizing.enabled = enabled
    if enabled:
        bot.config.risk.max_position_size_pct = 8.0
        bot.config.risk.max_position_per_symbol_pct = 8.0
        bot.config.risk.max_portfolio_heat_pct = 8.0
    bot.risk_manager.current_equity.return_value = 100.0
    bot.risk_manager.stop_costs_per_unit.side_effect = lambda entry, stop: entry * 0.0026
    bot.strategy.analyze.return_value = TrendSetup(p, stop, target)
    bot.exchange.fetch_orderbook.return_value = {"bids": [[100.0, 10.0]], "asks": [[100.0, 10.0]]}
    return bot


def _run(bot, monkeypatch):
    from tests.test_rr_position_sizing import run
    run(bot, monkeypatch)


def test_e2e_flag_on_sizes_by_probability_and_passes_leverage(monkeypatch):
    bot = _bot(0.75)
    _run(bot, monkeypatch)
    args = bot.exchange.create_market_order.call_args.args
    assert args[3]["leverage"] == pytest.approx(20.0)
    notional = args[2] * 100.0
    assert 0 < notional <= 800.0 + 1e-9
    assert notional / args[3]["leverage"] <= 40.0 + 1e-9
    assert notional * (0.02 + 0.0026) <= 10.0                 # opt-in paper 10% stop-risk ceiling


def test_e2e_lower_probability_means_lower_leverage_and_risk(monkeypatch):
    hi, lo = _bot(0.70), _bot(0.66)
    _run(hi, monkeypatch); _run(lo, monkeypatch)
    ah, al = hi.exchange.create_market_order.call_args.args, lo.exchange.create_market_order.call_args.args
    assert al[3]["leverage"] < ah[3]["leverage"] and al[2] < ah[2]


def test_e2e_no_edge_places_no_order(monkeypatch):
    bot = _bot(0.30)
    _run(bot, monkeypatch)
    bot.exchange.create_market_order.assert_not_called()


def test_e2e_flag_off_is_the_old_flat_path(monkeypatch):
    bot = _bot(0.75, enabled=False)
    _run(bot, monkeypatch)
    args = bot.exchange.create_market_order.call_args.args
    assert "leverage" not in args[3]                          # no leverage requested
    assert args[2] * 100.0 == pytest.approx(10.0)             # the risk manager's size, untouched


def test_flag_default_entry_mode_is_market():
    cfg = main.build_config_from_args(ARGS + ["--trend-sr-sizing"], environ={})
    assert cfg.execution.entry_mode == "market"
