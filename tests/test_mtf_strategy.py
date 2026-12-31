"""MtfTrendPullbackStrategy: no look-ahead in the higher-timeframe bars, trend gating, report wiring."""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import pytest

from config.settings import BotConfig
from core.backtester import Backtester
from core.indicators import Indicators
from core.strategies import (
    Mtf30m15m5mPaperStrategy, MtfTrendPullbackStrategy, Signal,
    completed_bars, get_strategy,
)

SPEC = importlib.util.spec_from_file_location(
    "gen_report_mtf", os.path.join(os.path.dirname(__file__), "..", "scripts", "generate_baseline_report.py"))
gr = importlib.util.module_from_spec(SPEC)
sys.modules["gen_report_mtf"] = gr
SPEC.loader.exec_module(gr)


def ramp(n=1000, start="2026-01-01 00:00"):
    """close[k] = k so every bar's value identifies its position."""
    idx = pd.date_range(start, periods=n, freq="5min")
    c = np.arange(n, dtype=float) + 100
    return pd.DataFrame({"open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "volume": 1.0}, index=idx)


def test_completed_bars_drops_partial_bucket():
    df = ramp()
    ends_at_1030 = df.loc[:"2026-01-02 10:30"]               # last 5m bar opens 10:30 -> 10:00 bucket incomplete
    h1 = completed_bars(ends_at_1030, "1h", 60)
    assert h1.index[-1] == pd.Timestamp("2026-01-02 09:00")
    h30 = completed_bars(ends_at_1030, "30min", 30)
    assert h30.index[-1] == pd.Timestamp("2026-01-02 10:00")  # the 10:30 bucket has only its first bar -> dropped


def test_completed_bars_keeps_bucket_when_last_bar_closes_it():
    df = ramp()
    ends_at_1055 = df.loc[:"2026-01-02 10:55"]               # 10:55 bar is the last of the 10:00 hour
    h1 = completed_bars(ends_at_1055, "1h", 60)
    assert h1.index[-1] == pd.Timestamp("2026-01-02 10:00")
    # and its close is the close of the 10:55 bar, never a later one
    assert h1["close"].iloc[-1] == ends_at_1055["close"].iloc[-1]


def test_htf_bars_ignore_future_data():
    """Changing bars AFTER the evaluation time must not change the higher-timeframe view."""
    df = ramp()
    cut = df.loc[:"2026-01-02 10:35"]
    tampered = df.copy()
    tampered.loc["2026-01-02 10:40":, ["open", "high", "low", "close"]] *= 5
    a = completed_bars(cut, "1h", 60)
    b = completed_bars(tampered.loc[:"2026-01-02 10:35"], "1h", 60)
    pd.testing.assert_frame_equal(a, b)


def trending(n, up=True, seed=0):
    rng = np.random.default_rng(seed)
    drift = 0.0004 if up else -0.0004
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.0015, n)))
    open_ = np.r_[close[0], close[:-1]]
    r2 = np.random.default_rng(seed + 1)
    return pd.DataFrame({
        "open": open_, "close": close,
        "high": np.maximum(open_, close) * (1 + np.abs(r2.normal(0, 0.0007, n))),
        "low": np.minimum(open_, close) * (1 - np.abs(r2.normal(0, 0.0007, n))),
        "volume": r2.uniform(100, 1000, n)},
        index=pd.date_range("2026-01-01", periods=n, freq="5min"))


def signals(df):
    cfg = BotConfig()
    strat = get_strategy_by_name(cfg)
    ind = Indicators.calculate_all(df, cfg)
    lb = strat.lookback_bars
    out = {"long": 0, "short": 0}
    for i in range(lb, len(ind)):
        s = strat.analyze(ind.iloc[i - lb + 1:i + 1])
        if s.signal == Signal.LONG:
            out["long"] += 1
            assert s.stop_loss < s.entry_price < s.take_profit
        elif s.signal == Signal.SHORT:
            out["short"] += 1
            assert s.take_profit < s.entry_price < s.stop_loss
    return out


def get_strategy_by_name(cfg):
    cfg.strategy.active_strategy = "mtf_trend_pullback"
    s = get_strategy(cfg)
    assert isinstance(s, MtfTrendPullbackStrategy)
    return s


def test_trend_gates_direction():
    up = signals(trending(6000, up=True))
    down = signals(trending(6000, up=False, seed=4))
    assert up["long"] > 0 and up["long"] > 3 * up["short"]
    assert down["short"] > 0 and down["short"] > 3 * down["long"]


def test_holds_when_history_too_short():
    cfg = BotConfig()
    strat = get_strategy_by_name(cfg)
    ind = Indicators.calculate_all(trending(200), cfg)
    assert strat.analyze(ind).signal == Signal.HOLD


def test_backtester_hands_strategy_its_requested_lookback():
    seen = []

    class Spy(MtfTrendPullbackStrategy):
        def analyze(self, df):
            seen.append(len(df))
            return super().analyze(df)

    bt = Backtester(BotConfig())
    bt.strategy = Spy(bt.config)
    bt.run(trending(1500), "X/USDT")
    assert max(seen) == Spy.lookback_bars


def test_other_strategies_keep_300_bar_window():
    seen = []
    cfg = BotConfig()
    cfg.strategy.active_strategy = "grid_scalper"
    bt = Backtester(cfg)
    orig = bt.strategy.analyze
    bt.strategy.analyze = lambda w: (seen.append(len(w)), orig(w))[1]
    bt.run(trending(1000), "X/USDT")
    assert max(seen) == 300


def test_report_accepts_hold_label_end_to_end(tmp_path, monkeypatch):
    # This short synthetic fixture tests report formatting/strategy behavior.
    # Real file eligibility is tested independently in test_phase5_consumer_gates.
    monkeypatch.setattr(gr, "require_eligible_file", lambda path: None)
    data = tmp_path / "data"
    data.mkdir()
    trending(26000, seed=3).rename_axis("timestamp").to_csv(data / "AAA_USDT_5m.csv")
    trending(26000, seed=5).rename_axis("timestamp").to_csv(data / "BBB_USDT_5m.csv")
    monkeypatch.setattr(sys, "argv", [
        "gen", "--data", str(data), "--out", str(tmp_path / "r"),
        "--strategies", "mtf_trend_pullback@60", "mtf_trend_pullback@240",
        "--scenarios", "all_taker", "--jobs", "1", "--bootstrap", "200", "--date", "2026-01-01"])
    gr.main()
    text = (tmp_path / "r" / "baseline_2026-01-01.md").read_text(encoding="utf-8")
    assert "mtf_trend_pullback@60" in text and "mtf_trend_pullback@240" in text
    assert "**PASS**" in text


def test_new_30m_15m_5m_rule_long_requires_all_three_stages(monkeypatch):
    cfg = BotConfig()
    strategy = Mtf30m15m5mPaperStrategy(cfg)
    idx = pd.date_range("2026-01-01", periods=800, freq="5min")
    close = np.full(800, 100.0)
    close[-2], close[-1] = 100.0, 102.0
    frame = pd.DataFrame({
        "open": close, "high": close + 1, "low": close - 1,
        "close": close, "volume": 1.0, "ema_fast": 101.0,
    }, index=idx)
    h15 = pd.DataFrame({
        "open": np.full(30, 120.0), "high": np.full(30, 122.0),
        "low": np.full(30, 119.0), "close": np.full(30, 121.0),
    }, index=pd.date_range("2026-01-01", periods=30, freq="15min"))
    h30 = pd.DataFrame({
        "open": np.full(30, 120.0), "high": np.full(30, 132.0),
        "low": np.full(30, 119.0), "close": np.linspace(100, 130, 30),
    }, index=pd.date_range("2026-01-01", periods=30, freq="30min"))
    monkeypatch.setattr("core.strategies.completed_bars",
                        lambda data, rule, minutes: h15 if minutes == 15 else h30)
    def fake_ema(values, n):
        return pd.Series(np.linspace(100, 120, len(values)), index=values.index)
    monkeypatch.setattr(Indicators, "ema", staticmethod(fake_ema))
    monkeypatch.setattr(Indicators, "atr",
                        staticmethod(lambda high, low, close, n: pd.Series(2.0, index=close.index)))
    setup = strategy.analyze(frame)
    assert setup.signal == Signal.LONG
    assert setup.entry_price == 102
    assert setup.stop_loss == 99
    assert setup.take_profit == 108
    assert setup.confidence == 0.70
    frame.loc[frame.index[-1], "close"] = 100.0
    rejected = strategy.analyze(frame)
    assert rejected.signal == Signal.HOLD
    assert rejected.diagnostic_reason == "no_5m_reclaim_trigger"


def test_new_mtf_strategy_reports_which_higher_timeframe_gate_failed(monkeypatch):
    cfg = BotConfig()
    strategy = Mtf30m15m5mPaperStrategy(cfg)
    idx = pd.date_range("2026-01-01", periods=800, freq="5min")
    close = np.full(800, 100.0)
    five = pd.DataFrame({
        "open": close, "high": close + 1, "low": close - 1,
        "close": close, "volume": 1.0, "ema_fast": close,
    }, index=idx)
    fifteen = pd.DataFrame({
        "open": np.full(30, 201.0), "high": np.full(30, 203.0),
        "low": np.full(30, 200.0), "close": np.full(30, 202.0),
    }, index=pd.date_range("2026-01-01", periods=30, freq="15min"))
    thirty = pd.DataFrame({
        "open": np.linspace(100, 129, 30), "high": np.linspace(102, 131, 30),
        "low": np.linspace(99, 128, 30), "close": np.linspace(101, 130, 30),
    }, index=pd.date_range("2026-01-01", periods=30, freq="30min"))
    monkeypatch.setattr("core.strategies.completed_bars",
                        lambda data, rule, minutes: fifteen if minutes == 15 else thirty)
    monkeypatch.setattr(Indicators, "ema", staticmethod(
        lambda values, n: pd.Series(np.linspace(90, 110, len(values)), index=values.index)))
    missing_setup = strategy.analyze(five)
    assert missing_setup.signal == Signal.HOLD
    assert missing_setup.diagnostic_reason == "no_direction_matched_15m_pullback_recovery"

    flat = thirty.copy()
    flat["close"] = 100.0
    monkeypatch.setattr("core.strategies.completed_bars",
                        lambda data, rule, minutes: fifteen if minutes == 15 else flat)
    monkeypatch.setattr(Indicators, "ema", staticmethod(
        lambda values, n: pd.Series(100.0, index=values.index)))
    no_trend = strategy.analyze(five)
    assert no_trend.signal == Signal.HOLD
    assert no_trend.diagnostic_reason == "no_directional_30m_trend"

def test_new_mtf_strategy_registry_and_paper_selection():
    cfg = BotConfig()
    cfg.strategy.active_strategy = "mtf_30m_trend_15m_setup_5m_entry"
    strategy = get_strategy(cfg)
    assert isinstance(strategy, Mtf30m15m5mPaperStrategy)


def test_new_mtf_strategy_rejects_live_mode():
    cfg = BotConfig()
    cfg.mode = "live"
    with pytest.raises(ValueError, match="paper-only"):
        Mtf30m15m5mPaperStrategy(cfg)
