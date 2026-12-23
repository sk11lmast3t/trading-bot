from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

import main
from core.trend_sr_early_exit import stagnation_due
from main import UnifiedCryptoBot

NOW = datetime(2026, 1, 1, 0, 20)


def test_stagnation_due_needs_age_and_a_small_net():
    assert stagnation_due(0.1, 5.0, 6 * 60, 6, 0.25)          # old enough, |net| 0.1 <= 1.25
    assert stagnation_due(-1.25, 5.0, 6 * 60, 6, 0.25)        # exactly on the band edge
    assert not stagnation_due(0.1, 5.0, 6 * 60 - 1, 6, 0.25)  # one minute too young
    assert not stagnation_due(3.0, 5.0, 600, 6, 0.25)         # clearly in profit
    assert not stagnation_due(-3.0, 5.0, 600, 6, 0.25)        # clearly losing: the stop decides
    assert not stagnation_due(0.1, 0.0, 600, 6, 0.25)         # no risk known
    assert not stagnation_due(0.1, 5.0, 600, 0, 0.25)         # off
    assert not stagnation_due(0.1, 5.0, 600, 6, 0.0)
    assert not stagnation_due(float("nan"), 5.0, 600, 6, 0.25)


def make_bot(close, *, hours, band=0.25, held_hours=7.0, early_r=0.0, strategy="trend_sr_prob",
             mode="paper"):
    entry = 100
    idx = pd.date_range("2026-01-01 00:00", periods=3, freq="5min")
    frame = pd.DataFrame({"open": [entry] * 3, "high": [max(close, entry) + 1] * 3,
                          "low": [min(close, entry) - 1] * 3, "close": [entry, close, close]}, index=idx)
    bot = UnifiedCryptoBot.__new__(UnifiedCryptoBot)
    bot.config = SimpleNamespace(
        mode=mode,
        scalping=SimpleNamespace(timeframe="5m", stop_loss_pct=.05, take_profit_pct=.10, max_hold_cycles=60),
        risk=SimpleNamespace(max_hold_time_minutes=525600),
        trend_sr_sizing=SimpleNamespace(enabled=True, early_exit_r=early_r, stagnation_hours=hours,
                                        stagnation_band_r=band),
        backtest=SimpleNamespace(slippage=.001, taker_fee=.0005))
    bot.clock = lambda: NOW
    bot.exchange = MagicMock()
    bot.exchange.get_position.return_value = {"entryPrice": entry, "contracts": 1, "side": "long"}
    bot.exchange.fetch_ohlcv.return_value = frame
    bot.exchange.liquidation_price = MagicMock(return_value=None)
    bot.position_targets = {"X": {"sl": 95, "tp": 110, "strategy": strategy,
                                   "signal_bar_open": "2026-01-01T00:00:00"}}
    bot.paper_trade_meta = {"X": {"entry_fee": 0.05, "entry_slippage": 0.03}}
    bot.position_entry_cycle = {"X": 0}
    bot.cycle_count = 1
    bot.risk_manager = MagicMock()
    bot.risk_manager.open_positions = {"X": {"entry_time": NOW - timedelta(hours=held_hours)}}
    bot.risk_manager.check_trailing_stop.return_value = (False, "")
    bot.active_decisions = {}
    bot._close_position = MagicMock()
    return bot


def reasons(bot):
    return [c[0][3] for c in bot._close_position.call_args_list]


def test_flat_old_trade_is_closed_as_stagnation():
    bot = make_bot(100.2, hours=6)               # net about -0.03, R = 5, band 1.25
    bot.check_exits("X")
    assert reasons(bot) == ["STAGNATION EXIT"]


def test_young_trade_is_left_alone():
    bot = make_bot(100.2, hours=6, held_hours=2.0)
    bot.check_exits("X")
    assert reasons(bot) == []


def test_trade_in_profit_or_loss_beyond_the_band_is_left_alone():
    for close in (103.3, 97.0):                   # net about +3.06 and -3.2: both outside 1.25
        bot = make_bot(close, hours=6)
        bot.check_exits("X")
        assert reasons(bot) == []


def test_off_by_default_and_other_strategies_or_live_mode_are_untouched():
    for kwargs in ({"hours": 0.0}, {"hours": 6, "strategy": "ema_rsi_atr"}, {"hours": 6, "mode": "live"}):
        bot = make_bot(100.2, **kwargs)
        bot.check_exits("X")
        assert "STAGNATION EXIT" not in reasons(bot)


def test_early_profit_exit_still_wins_when_both_are_on():
    bot = make_bot(106, hours=6, band=0.9, early_r=1.0)
    bot.check_exits("X")
    assert reasons(bot) == ["EARLY PROFIT EXIT"]


ARGS = ["--parity", "--exchange", "kucoinfutures", "--strategy", "trend_sr_prob",
        "--timeframe", "5m", "--symbols", "ETH/USDT:USDT", "--disable-portfolio-profit-target"]


def test_cli_gating_defaults_and_limits():
    cfg = main.build_config_from_args(ARGS + ["--trend-sr-sizing"], environ={})
    assert cfg.trend_sr_sizing.stagnation_hours == 0.0
    cfg = main.build_config_from_args(ARGS + ["--trend-sr-sizing", "--trend-sr-stagnation-hours", "48"],
                                      environ={})
    assert cfg.trend_sr_sizing.stagnation_hours == 48.0 and cfg.trend_sr_sizing.stagnation_band_r == 0.25
    cfg = main.build_config_from_args(
        ARGS + ["--trend-sr-sizing", "--trend-sr-stagnation-hours", "24", "--trend-sr-stagnation-band-r", "0.5"],
        environ={})
    assert cfg.trend_sr_sizing.stagnation_band_r == 0.5
    for extra in (["--trend-sr-stagnation-hours", "48"],
                  ["--trend-sr-sizing", "--trend-sr-stagnation-band-r", "0.25"],
                  ["--trend-sr-sizing", "--trend-sr-stagnation-hours", "0"],
                  ["--trend-sr-sizing", "--trend-sr-stagnation-hours", "nan"],
                  ["--trend-sr-sizing", "--trend-sr-stagnation-hours", "9000"],
                  ["--trend-sr-sizing", "--trend-sr-stagnation-hours", "24", "--trend-sr-stagnation-band-r", "1"],
                  ["--trend-sr-sizing", "--trend-sr-stagnation-hours", "24", "--trend-sr-stagnation-band-r", "0"]):
        with pytest.raises(SystemExit):
            main.build_config_from_args(ARGS + extra, environ={})


def test_summary_mentions_the_stagnation_exit_only_when_on():
    on = str(main.effective_config_summary(main.build_config_from_args(
        ARGS + ["--trend-sr-sizing", "--trend-sr-stagnation-hours", "48"], environ={})))
    assert "'stagnation exit': 'closes a trade held >= 48h" in on
    off = str(main.effective_config_summary(main.build_config_from_args(
        ARGS + ["--trend-sr-sizing"], environ={})))
    assert "'stagnation exit': 'off'" in off
