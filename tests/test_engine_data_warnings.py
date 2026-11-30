"""A broken or stale data feed must be visible in the log, not look like a quiet market."""
import logging

import numpy as np
import pandas as pd

from config.settings import BotConfig
from core.strategies import Signal, TradeSetup
from core.strategy_engine import STRATEGIES, StrategyEngine, StrategyInfo

LOGGER = "core.strategy_engine"


class Hold:
    def __init__(self, config):
        pass

    def analyze(self, frame):
        return TradeSetup(Signal.HOLD)


def candles(count=40, freq="5min"):
    index = pd.date_range("2026-01-01", periods=count, freq=freq)
    close = np.linspace(100, 104, count)
    return pd.DataFrame({
        "open": close, "high": close + 1, "low": close - 1,
        "close": close, "volume": np.full(count, 100.0),
    }, index=index)


class Feed:
    def __init__(self, frame=None, error=None):
        self.frame, self.error, self.calls = frame, error, 0

    def fetch_ohlcv(self, symbol, timeframe, limit):
        self.calls += 1
        if self.error:
            raise self.error
        return self.frame


def make_engine(monkeypatch):
    monkeypatch.setitem(STRATEGIES, "fixture_hold", StrategyInfo("fixture_hold", Hold, (), 1, "both"))
    return StrategyEngine(["fixture_hold"], ["5m"], BotConfig())


def warnings(caplog):
    return [r for r in caplog.records if r.name == LOGGER and r.levelno == logging.WARNING]


FRESH = pd.Timestamp("2026-01-01 03:20")
STALE = pd.Timestamp("2026-01-02 12:00")


def test_fresh_feed_logs_no_warning(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    engine = make_engine(monkeypatch)
    engine.evaluate(Feed(candles()), "BTC/USDT", now=FRESH)
    assert warnings(caplog) == []


def test_stale_feed_logs_one_clear_warning(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    engine = make_engine(monkeypatch)
    setup, frame, timeframe, bar = engine.evaluate(Feed(candles()), "BTC/USDT", now=STALE)
    assert setup.signal == Signal.HOLD and frame is None
    records = warnings(caplog)
    assert len(records) == 1
    text = records[0].getMessage()
    assert "BTC/USDT" in text and "5m" in text
    assert "stale last completed candle" in text and "h ago" in text
    assert engine.last_support[("BTC/USDT", "5m")] == "stale last completed candle"


def test_repeated_cycles_are_throttled_then_warn_again(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    engine = make_engine(monkeypatch)
    feed = Feed(candles())
    engine.evaluate(feed, "BTC/USDT", now=STALE)
    engine.evaluate(feed, "BTC/USDT", now=STALE + pd.Timedelta(minutes=10))
    assert len(warnings(caplog)) == 1
    engine.evaluate(feed, "BTC/USDT", now=STALE + pd.Timedelta(minutes=31))
    assert len(warnings(caplog)) == 2


def test_each_symbol_is_throttled_separately(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    engine = make_engine(monkeypatch)
    feed = Feed(candles())
    engine.evaluate(feed, "BTC/USDT", now=STALE)
    engine.evaluate(feed, "ETH/USDT", now=STALE)
    assert len(warnings(caplog)) == 2


def test_empty_feed_is_reported(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    engine = make_engine(monkeypatch)
    engine.evaluate(Feed(candles().iloc[0:0]), "BTC/USDT", now=FRESH)
    assert "no candle data returned" in warnings(caplog)[0].getMessage()


def test_fetch_error_is_reported_and_does_not_raise(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    engine = make_engine(monkeypatch)
    setup, frame, _, _ = engine.evaluate(
        Feed(error=RuntimeError("exchange down")), "BTC/USDT", now=FRESH)
    assert setup.signal == Signal.HOLD and frame is None
    text = warnings(caplog)[0].getMessage()
    assert "RuntimeError" in text and "exchange down" in text
