import math
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

import main
from core.trend_sr_early_exit import early_exit_due, estimate_net_pnl, stop_risk
from main import UnifiedCryptoBot


def test_net_pnl_matches_the_engine_close_formula():
    # long 1 contract, +6 gross; entry 0.05+0.03, exit fee 0.05% and slippage 0.1% of 106
    net = estimate_net_pnl("long", 100, 106, 1, entry_fee=0.05, entry_slippage=0.03,
                           exit_fee_rate=0.0005, exit_slippage_rate=0.001)
    assert net == pytest.approx(6 - 0.05 - 0.03 - 106 * 0.0015)


def test_net_pnl_short_and_funding():
    net = estimate_net_pnl("short", 100, 94, 2, funding_rate=0.0001, hold_minutes=480)
    assert net == pytest.approx(12 - 100 * 2 * 0.0001)


def test_stop_risk_prefers_planned_then_distance():
    assert stop_risk(100, 95, 2, planned=0.5) == 0.5
    assert stop_risk(100, 95, 2) == 10
    assert stop_risk(100, 100, 2) is None
    assert stop_risk(100, 95, 2, planned=float("nan")) == 10


def test_early_exit_due_needs_net_at_or_above_r_times_risk():
    assert early_exit_due(5.0, 5.0, 1.0)
    assert not early_exit_due(4.99, 5.0, 1.0)
    assert early_exit_due(2.5, 5.0, 0.5)
    assert not early_exit_due(5.0, 0.0, 1.0)
    assert not early_exit_due(5.0, 5.0, 0.0)
    assert not early_exit_due(float("nan"), 5.0, 1.0)


def make_bot(close, *, early_r, side="long", strategy="trend_sr_prob", mode="paper",
             sl=95, tp=110, entry=100):
    high = max(close, entry) + 1
    low = min(close, entry) - 1
    idx = pd.date_range("2026-01-01 00:00", periods=3, freq="5min")
    frame = pd.DataFrame({"open": [entry, entry, entry], "high": [entry + 1, high, high],
                          "low": [entry - 1, low, low], "close": [entry, close, close]}, index=idx)
    bot = UnifiedCryptoBot.__new__(UnifiedCryptoBot)
    bot.config = SimpleNamespace(
        mode=mode,
        scalping=SimpleNamespace(timeframe="5m", stop_loss_pct=.05, take_profit_pct=.10,
                                 max_hold_cycles=60),
        risk=SimpleNamespace(max_hold_time_minutes=4320),
        trend_sr_sizing=SimpleNamespace(enabled=True, early_exit_r=early_r),
        backtest=SimpleNamespace(slippage=.001, taker_fee=.0005))
    bot.clock = lambda: datetime(2026, 1, 1, 0, 20)
    bot.exchange = MagicMock()
    bot.exchange.get_position.return_value = {"entryPrice": entry, "contracts": 1, "side": side}
    bot.exchange.fetch_ohlcv.return_value = frame
    bot.exchange.liquidation_price = MagicMock(return_value=None)
    bot.position_targets = {"X": {"sl": sl, "tp": tp, "strategy": strategy,
                                   "signal_bar_open": "2026-01-01T00:00:00"}}
    bot.paper_trade_meta = {"X": {"entry_fee": 0.05, "entry_slippage": 0.03}}
    bot.position_entry_cycle = {"X": 0}
    bot.cycle_count = 1
    bot.risk_manager = MagicMock()
    bot.risk_manager.open_positions = {}
    bot.risk_manager.check_trailing_stop.return_value = (False, "")
    bot.active_decisions = {}
    bot._close_position = MagicMock()
    return bot


def test_long_closes_early_once_net_reaches_one_r():
    bot = make_bot(106, early_r=1.0)             # R = 5; net = 6 - 0.08 - 0.159 = 5.76
    bot.check_exits("X")
    bot._close_position.assert_called_once()
    assert bot._close_position.call_args[0][3] == "EARLY PROFIT EXIT"


def test_costs_keep_it_open_when_gross_is_one_r_but_net_is_not():
    bot = make_bot(105.1, early_r=1.0)           # gross 5.1, net about 4.86 < 5
    bot.check_exits("X")
    bot._close_position.assert_not_called()


def test_short_closes_early_too():
    bot = make_bot(94, early_r=1.0, side="short", sl=105, tp=90)
    bot.check_exits("X")
    assert bot._close_position.call_args[0][3] == "EARLY PROFIT EXIT"


def test_off_by_default_and_other_strategies_or_live_mode_are_untouched():
    for kwargs in ({"early_r": 0.0}, {"early_r": 1.0, "strategy": "ema_rsi_atr"},
                   {"early_r": 1.0, "mode": "live"}):
        bot = make_bot(106, **kwargs)
        bot.check_exits("X")
        reasons = [c[0][3] for c in bot._close_position.call_args_list]
        assert "EARLY PROFIT EXIT" not in reasons


def test_planned_stop_risk_from_the_journal_sets_r():
    bot = make_bot(103, early_r=1.0)             # distance R would be 5 (no exit); planned R is 2
    bot.position_targets["X"]["journal_entry"] = {"planned_stop_loss_risk": 2.0}
    bot.check_exits("X")                          # net about 2.8 >= 2
    assert bot._close_position.call_args[0][3] == "EARLY PROFIT EXIT"


def test_stop_loss_still_wins_over_early_exit():
    bot = make_bot(106, early_r=1.0, sl=99.5, tp=120)   # bar low 99 touches the stop first
    bot.check_exits("X")
    bot._close_position.assert_called_once()
    assert bot._close_position.call_args[0][3] == "STOP LOSS"


ARGS = ["--parity", "--exchange", "kucoinfutures", "--strategy", "trend_sr_prob",
        "--timeframe", "5m", "--symbols", "ETH/USDT:USDT", "--disable-portfolio-profit-target"]


def test_cli_gating_and_default_off():
    cfg = main.build_config_from_args(ARGS + ["--trend-sr-sizing"], environ={})
    assert cfg.trend_sr_sizing.early_exit_r == 0.0
    cfg = main.build_config_from_args(ARGS + ["--trend-sr-sizing", "--trend-sr-early-exit-r", "1"],
                                      environ={})
    assert cfg.trend_sr_sizing.early_exit_r == 1.0
    for extra in (["--trend-sr-early-exit-r", "1"],
                  ["--trend-sr-sizing", "--trend-sr-early-exit-r", "0"],
                  ["--trend-sr-sizing", "--trend-sr-early-exit-r", "-1"],
                  ["--trend-sr-sizing", "--trend-sr-early-exit-r", "50"],
                  ["--trend-sr-sizing", "--trend-sr-early-exit-r", "nan"]):
        with pytest.raises(SystemExit):
            main.build_config_from_args(ARGS + extra, environ={})


def test_effective_config_summary_mentions_the_early_exit():
    cfg = main.build_config_from_args(ARGS + ["--trend-sr-sizing", "--trend-sr-early-exit-r", "1"],
                                      environ={})
    text = str(main.effective_config_summary(cfg))
    assert "early profit exit" in text and ">= 1R" in text
    off = str(main.effective_config_summary(
        main.build_config_from_args(ARGS + ["--trend-sr-sizing"], environ={})))
    assert "'early profit exit': 'off'" in off
