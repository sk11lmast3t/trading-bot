from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd

from main import UnifiedCryptoBot


def bot_for_liq(frame, *, sizing_enabled, liq_price, sl, tp, side="long", entry=100):
    bot = UnifiedCryptoBot.__new__(UnifiedCryptoBot)
    bot.config = SimpleNamespace(
        mode="paper",
        scalping=SimpleNamespace(timeframe="5m", stop_loss_pct=.05,
                                 take_profit_pct=.10, max_hold_cycles=60),
        risk=SimpleNamespace(max_hold_time_minutes=60),
        trend_sr_sizing=SimpleNamespace(enabled=sizing_enabled))
    bot.config.backtest = SimpleNamespace(slippage=.001, taker_fee=.0005)
    bot.clock = lambda: datetime(2026, 1, 1, 0, 20)
    bot.exchange = MagicMock()
    bot.exchange.get_position.return_value = {"entryPrice": entry, "contracts": 1,
                                              "side": side}
    bot.exchange.fetch_ohlcv.return_value = frame
    bot.exchange.liquidation_price = MagicMock(return_value=liq_price)
    bot.position_targets = {"X": {"sl": sl, "tp": tp,
                                   "signal_bar_open": "2026-01-01T00:00:00"}}
    bot.position_entry_cycle = {"X": 0}
    bot.cycle_count = 1
    bot.risk_manager = MagicMock()
    bot.risk_manager.open_positions = {}
    bot.risk_manager.check_trailing_stop.return_value = (False, "")
    bot.active_decisions = {}
    bot._close_position = MagicMock()
    return bot


def long_frame():
    # bar 0 is the signal bar (ignored); bar 1 dips to 89: below liquidation 91,
    # above the stop at 80 and below the target at 110
    idx = pd.date_range("2026-01-01 00:00", periods=3, freq="5min")
    return pd.DataFrame({"open": [100, 100, 100], "high": [101, 101, 101],
                         "low": [99, 89, 99], "close": [100, 95, 100]}, index=idx)


def short_frame():
    idx = pd.date_range("2026-01-01 00:00", periods=3, freq="5min")
    return pd.DataFrame({"open": [100, 100, 100], "high": [101, 110, 101],
                         "low": [99, 99, 99], "close": [100, 105, 100]}, index=idx)


def test_long_liquidation_fires_with_trend_sr_sizing():
    bot = bot_for_liq(long_frame(), sizing_enabled=True, liq_price=91.0, sl=80, tp=110)
    bot.check_exits("X")
    bot._close_position.assert_called_once()
    args, kwargs = bot._close_position.call_args
    assert args[3] == "Paper liquidation"
    assert args[2] == 91.0


def test_short_liquidation_fires_with_trend_sr_sizing():
    bot = bot_for_liq(short_frame(), sizing_enabled=True, liq_price=109.0, sl=120, tp=90,
                      side="short")
    bot.check_exits("X")
    bot._close_position.assert_called_once()
    args, kwargs = bot._close_position.call_args
    assert args[3] == "Paper liquidation"
    assert args[2] == 109.0


def test_no_liquidation_check_when_neither_mode_is_on():
    bot = bot_for_liq(long_frame(), sizing_enabled=False, liq_price=91.0, sl=80, tp=110)
    bot.check_exits("X")
    bot._close_position.assert_not_called()


def test_liquidation_precedes_stop_when_ohlc_order_is_ambiguous():
    bot = bot_for_liq(long_frame(), sizing_enabled=True, liq_price=91.0, sl=95, tp=110)
    bot.check_exits("X")
    args, kwargs = bot._close_position.call_args
    assert args[3] == "Paper liquidation"
    assert args[2] == 91.0
