"""Opt-in R:R position sizing: 25% at R:R 2.0 rising to 40% at 4.0, off by default."""
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import main
from config.settings import BotConfig
from core.strategies import Signal
from main import UnifiedCryptoBot, rr_position_pct, scale_size_by_rr

PARAMS = SimpleNamespace(min_pct=0.25, max_pct=0.40, rr_low=2.0, rr_high=4.0, total_cap_pct=0.50)
BASE = ["paper", "--min-rr-after-costs", "2.0", "--capital", "100",
        "--disable-portfolio-profit-target"]


# ---- the mapping -------------------------------------------------------------
@pytest.mark.parametrize("rr, expected", [
    (1.0, 0.25), (2.0, 0.25), (3.0, 0.325), (4.0, 0.40), (6.0, 0.40),
])
def test_rr_position_pct_is_linear_and_clamped(rr, expected):
    assert rr_position_pct(rr, 2.0, 4.0, 0.25, 0.40) == pytest.approx(expected)


@pytest.mark.parametrize("rr", [None, "x", float("nan"), float("inf")])
def test_unusable_rr_gives_no_size(rr):
    assert rr_position_pct(rr, 2.0, 4.0, 0.25, 0.40) is None
    size, pct = scale_size_by_rr(1.0, 100.0, rr, 100.0, 0.0, PARAMS)
    assert size == 0.0 and pct is None


def test_target_size_is_used_when_risk_budget_allows_more():
    size, pct = scale_size_by_rr(5.0, 100.0, 3.0, 100.0, 0.0, PARAMS)
    assert pct == pytest.approx(0.325)
    assert size * 100.0 == pytest.approx(32.5)


def test_stop_risk_budget_size_is_never_increased():
    size, _ = scale_size_by_rr(0.10, 100.0, 4.0, 100.0, 0.0, PARAMS)
    assert size == pytest.approx(0.10)


def test_second_position_is_trimmed_to_the_total_notional_cap():
    size, _ = scale_size_by_rr(5.0, 100.0, 4.0, 100.0, 25.0, PARAMS)  # 40% target, 25% open
    assert size * 100.0 == pytest.approx(25.0)  # 50% cap leaves 25


def test_no_room_means_no_trade():
    size, pct = scale_size_by_rr(5.0, 100.0, 3.0, 100.0, 50.0, PARAMS)
    assert size == 0.0 and pct == pytest.approx(0.325)


# ---- configuration --------------------------------------------------------------
def test_defaults_are_unchanged_without_the_flag():
    plain = main.build_config_from_args(BASE, environ={})
    assert getattr(plain, "rr_sizing", None) is None
    assert plain.risk.max_position_size_pct == 0.1
    assert plain.risk.max_position_per_symbol_pct == 0.15
    assert plain.risk.max_portfolio_heat_pct == 0.95
    assert main.effective_config_summary(plain)["RR POSITION SIZING"] == "OFF"


def test_flag_sets_caps_and_two_positions():
    cfg = main.build_config_from_args(BASE + ["--scale-size-by-rr"], environ={})
    assert (cfg.rr_sizing.min_pct, cfg.rr_sizing.max_pct) == (0.25, 0.40)
    assert (cfg.rr_sizing.rr_low, cfg.rr_sizing.rr_high) == (2.0, 4.0)
    assert cfg.rr_sizing.total_cap_pct == 0.50
    assert cfg.risk.max_position_size_pct == 0.40
    assert cfg.risk.max_position_per_symbol_pct == 0.40
    assert cfg.risk.max_portfolio_heat_pct == 0.50
    assert cfg.risk.max_open_positions == 2 and cfg.scalping.max_positions == 2
    assert "25% at R:R 2" in main.effective_config_summary(cfg)["RR POSITION SIZING"]


@pytest.mark.parametrize("extra", [
    ["--scale-size-by-rr", "--adaptive-leverage"],
    ["--scale-size-by-rr", "--max-position-notional-pct", "0.25"],
    ["--scale-size-by-rr", "--min-position-pct", "0.6", "--max-position-pct", "0.4"],
    ["--scale-size-by-rr", "--rr-size-low", "4", "--rr-size-high", "2"],
    ["--scale-size-by-rr", "--max-total-position-pct", "0.2"],
    ["--scale-size-by-rr", "--max-open-positions", "3"],
    ["--min-position-pct", "0.3"],
])
def test_invalid_combinations_stop_at_startup(extra):
    with pytest.raises(SystemExit):
        main.build_config_from_args(BASE + extra, environ={})


def test_flag_without_rr_gate_is_refused():
    with pytest.raises(SystemExit):
        main.build_config_from_args(["paper", "--capital", "100", "--scale-size-by-rr"], environ={})


# ---- end to end through process_symbol -------------------------------------------
class Setup:
    def __init__(self, take_profit):
        self.signal = Signal.LONG
        self.entry_price = 100.0
        self.stop_loss = 99.0
        self.take_profit = take_profit
        self.strategy_name = "test"
        self.confidence = 0.9


def make_bot(take_profit, open_exposure=None, scaled=True, sized=0.9):
    cfg = BotConfig()
    cfg.mode = "paper"
    cfg.scalping.symbols = ["BTC/USDT"]
    cfg.scalping.scan_all_coins = False
    cfg.execution.entry_mode = "market"
    cfg.min_rr_after_costs = 2.0
    cfg.backtest.maker_fee = cfg.backtest.taker_fee = 0.001
    cfg.backtest.slippage = 0.0003
    cfg.backtest.funding_rate = 0.0
    cfg.risk.max_position_size_pct = 0.40
    cfg.risk.max_open_positions = 2
    if scaled:
        cfg.rr_sizing = PARAMS
    bot = UnifiedCryptoBot.__new__(UnifiedCryptoBot)
    bot.config = cfg
    bot.risk_manager = MagicMock()
    bot.risk_manager.can_trade.return_value = (True, "OK")
    bot.risk_manager.current_balance = 100.0
    bot.risk_manager.open_positions = {}
    bot.risk_manager.symbol_exposure = open_exposure or {}
    bot.risk_manager.calculate_position_size.return_value = sized
    bot.risk_manager.check_stop_loss_risk.return_value = (True, "OK", 0.01)
    bot.risk_manager.check_portfolio_heat.return_value = (True, "OK")
    bot.exchange = MagicMock()
    bot.exchange.get_position.return_value = None
    bot.exchange.create_market_order.return_value = {
        "id": "paper_1", "symbol": "BTC/USDT", "side": "buy", "amount": 0.1,
        "price": 100.0, "status": "closed", "filled": 0.1, "timestamp": "now"}
    bot.entries_blocked = False
    bot.cycle_count = 0
    bot.position_entry_cycle = {}
    bot.position_targets = {}
    bot.last_rejection_log = {}
    bot.gru_predictor = MagicMock()
    bot.gru_predictor.model = None
    bot.strategy = MagicMock()
    bot.strategy.analyze.return_value = Setup(take_profit)
    return bot


def run(bot, monkeypatch):
    dates = pd.date_range("2023-01-01", periods=50, freq="1min")
    df = pd.DataFrame({"open": [100] * 50, "high": [101] * 50, "low": [99] * 50,
                       "close": [100] * 50, "volume": [1000] * 50}, index=dates)
    bot.exchange.fetch_ohlcv.return_value = df
    from core.indicators import Indicators
    monkeypatch.setattr(Indicators, "calculate_all", MagicMock(return_value=df))
    bot.process_symbol("BTC/USDT")


def ordered_notional(bot):
    amount = bot.exchange.create_market_order.call_args.args[2]
    return amount * 100.0


def test_entry_is_sized_by_rr(monkeypatch):
    # TP 3%, stop 1%, costs 0.26%: R:R after costs is about 2.17 -> about 26.3% of $100
    bot = make_bot(103.0)
    run(bot, monkeypatch)
    rr = (0.03 - 0.0026) / (0.01 + 0.0026)
    assert ordered_notional(bot) == pytest.approx(100 * (0.25 + (rr - 2) / 2 * 0.15), rel=1e-6)


def test_high_rr_entry_reaches_the_maximum(monkeypatch):
    bot = make_bot(106.0)
    run(bot, monkeypatch)
    assert ordered_notional(bot) == pytest.approx(40.0)


def test_off_by_default_keeps_the_risk_manager_size(monkeypatch):
    bot = make_bot(103.0, scaled=False, sized=0.1)
    run(bot, monkeypatch)
    assert ordered_notional(bot) == pytest.approx(10.0)


def test_second_entry_is_trimmed_to_the_remaining_room(monkeypatch):
    bot = make_bot(106.0, open_exposure={"ETH/USDT": 25.0})
    run(bot, monkeypatch)
    assert ordered_notional(bot) == pytest.approx(25.0)


def test_entry_with_no_room_is_skipped(monkeypatch):
    bot = make_bot(106.0, open_exposure={"ETH/USDT": 50.0})
    run(bot, monkeypatch)
    bot.exchange.create_market_order.assert_not_called()
