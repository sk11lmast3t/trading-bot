"""Research-only dual liquidity engines: causality, symmetry and identity."""
import numpy as np
import pandas as pd
import pytest

from config.settings import BotConfig
from core.liquidity_engines import (
    BreakoutRetestContinuationStrategy, LiquiditySweepReversalStrategy,
    LiquidityZone, MarketContext, confirmed_swings, detect_liquidity_zones,
    market_structure,
)
from core.indicators import Indicators
from core.strategies import Signal, get_strategy
from core.strategy_engine import STRATEGIES, is_timeframe_compatible
from core.dual_probability import ENGINE_FEATURES


def _frame(index, close, *, open_=None, high=None, low=None, volume=None):
    close = np.asarray(close, dtype=float)
    open_ = close if open_ is None else np.asarray(open_, dtype=float)
    high = np.maximum(open_, close) + 1.0 if high is None else np.asarray(high, dtype=float)
    low = np.minimum(open_, close) - 1.0 if low is None else np.asarray(low, dtype=float)
    volume = np.full(len(close), 100.0) if volume is None else np.asarray(volume, dtype=float)
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "volume": volume}, index=index)


def _zone(side, lower, upper, stamp, *, symbol="BTC/USDT:USDT"):
    return LiquidityZone(
        zone_id=f"{symbol}:1h:{side}:{stamp.isoformat()}", symbol=symbol,
        timeframe="1h", side=side, lower=lower, upper=upper,
        created_at=stamp, confirmed_at=stamp, touches=1, zone_age_bars=3,
        previous_sweep_count=0, invalidated=False, importance=1.1, width_atr=0.1,
    )


def _context(side, *, engine):
    start = pd.Timestamp("2026-01-01T00:00:00Z")
    idx15 = pd.date_range(start, periods=30, freq="15min")
    close15 = np.full(30, 100.0)
    open15 = close15.copy()
    high15 = np.full(30, 101.0)
    low15 = np.full(30, 99.0)
    volume15 = np.full(30, 100.0)
    if engine == "sweep":
        if side > 0:
            high15[26] = 101.5
            open15[-1], high15[-1], low15[-1], close15[-1] = 100.5, 103.0, 99.1, 102.0
            zones = (
                _zone("support", 100.0, 100.2, idx15[0]),
                _zone("resistance", 108.0, 108.2, idx15[0]),
            )
        else:
            low15[26] = 98.5
            open15[-1], high15[-1], low15[-1], close15[-1] = 99.0, 101.0, 96.0, 98.0
            zones = (
                _zone("resistance", 99.8, 100.0, idx15[0]),
                _zone("support", 89.8, 90.0, idx15[0]),
            )
    else:
        breakout = 25
        if side > 0:
            close15[breakout], open15[breakout], high15[breakout], low15[breakout] = 102.0, 100.0, 102.6, 99.9
            volume15[breakout] = 200.0
            close15[26:29] = (102.0, 102.0, 102.0)
            open15[26:29] = (101.0, 101.0, 101.0)
            high15[26:29] = (102.5, 102.5, 102.5)
            low15[26:29] = (101.0, 101.0, 101.0)
            open15[-1], high15[-1], low15[-1], close15[-1] = 101.0, 102.0, 100.05, 101.5
            zones = (
                _zone("resistance", 100.0, 100.2, idx15[0]),
                _zone("resistance", 106.0, 106.2, idx15[0]),
            )
        else:
            close15[breakout], open15[breakout], high15[breakout], low15[breakout] = 98.0, 100.5, 100.6, 97.8
            volume15[breakout] = 200.0
            close15[26:29] = (98.0, 98.2, 98.1)
            open15[26:29] = (98.5, 98.4, 98.3)
            high15[26:29] = (99.0, 99.0, 99.0)
            low15[26:29] = (97.5, 97.5, 97.5)
            open15[-1], high15[-1], low15[-1], close15[-1] = 99.5, 99.9, 98.5, 99.0
            zones = (
                _zone("support", 99.8, 100.0, idx15[0]),
                _zone("support", 96.8, 97.0, idx15[0]),
            )
    fifteen = _frame(idx15, close15, open_=open15, high=high15, low=low15, volume=volume15)
    idx5 = pd.date_range(start, periods=800, freq="5min")
    close5 = np.full(800, 100.0)
    open5 = close5.copy()
    high5 = np.full(800, 101.0)
    low5 = np.full(800, 99.0)
    if engine == "sweep" and side > 0:
        open5[-1], high5[-1], low5[-1], close5[-1] = 101.0, 103.0, 100.5, 102.0
    elif engine == "sweep":
        open5[-1], high5[-1], low5[-1], close5[-1] = 99.0, 99.2, 96.0, 97.0
    elif side > 0:
        open5[-1], high5[-1], low5[-1], close5[-1] = 101.0, 103.0, 100.5, 102.0
    else:
        open5[-1], high5[-1], low5[-1], close5[-1] = 99.5, 100.0, 98.0, 99.0
    five = _frame(idx5, close5, open_=open5, high=high5, low=low5)
    if engine == "sweep" and side > 0:
        high5[-2] = 101.0
    elif engine == "sweep":
        low5[-2] = 98.0
    elif side > 0:
        high5[-2] = 101.5
    else:
        low5[-2] = 99.2
    five.iloc[-2, five.columns.get_loc("high")] = high5[-2]
    five.iloc[-2, five.columns.get_loc("low")] = low5[-2]
    empty = fifteen.iloc[:0]
    return MarketContext(five, fifteen, empty, empty, side, zones, "BTC/USDT:USDT")


def test_confirmed_swings_wait_for_right_side_bars():
    index = pd.date_range("2026-01-01", periods=8, freq="1h")
    high = np.array([101, 101, 101, 105, 101, 100, 101, 101], dtype=float)
    frame = _frame(index, np.full(8, 100.0), high=high)
    assert not any(side == "resistance" for _, _, side in confirmed_swings(frame.iloc[:5]))
    assert any(i == 3 and side == "resistance" for i, _, side in confirmed_swings(frame.iloc[:6]))


def test_zone_metadata_comes_from_confirmed_1h_swings():
    index = pd.date_range("2026-01-01", periods=60, freq="1h")
    high = np.full(60, 101.0)
    low = np.full(60, 99.0)
    high[10] = high[20] = 103.0
    frame = _frame(index, np.full(60, 100.0), high=high, low=low)
    zones = detect_liquidity_zones(frame, symbol="ETH/USDT:USDT")
    resistance = [zone for zone in zones if zone.side == "resistance"]
    assert resistance
    clustered = next(zone for zone in resistance if zone.kind == "equal_highs")
    assert clustered.symbol == "ETH/USDT:USDT"
    assert clustered.timeframe == "1h"
    assert clustered.created_at == index[10]
    assert clustered.confirmed_at == index[22] + pd.Timedelta(hours=1)
    assert clustered.zone_age_bars >= 0
    assert clustered.lower < clustered.upper
    assert clustered.invalidated is False


def test_market_structure_uses_confirmed_pivots_and_completed_close():
    index = pd.date_range("2026-01-01", periods=30, freq="15min")
    close = np.full(30, 100.0)
    high = np.full(30, 101.0)
    low = np.full(30, 99.0)
    high[[5, 10, 15]] = [103.0, 105.0, 107.0]
    low[[4, 9, 14]] = [97.0, 98.0, 99.0]
    close[-1], high[-1] = 108.0, 109.0
    frame = _frame(index, close, high=high, low=low)

    structure = market_structure(frame)

    assert structure is not None
    assert structure.higher_highs and structure.higher_lows
    assert structure.direction == 1
    assert structure.bullish_break
    assert not structure.bearish_break
    assert structure.latest_confirmed_high == 107.0
    assert structure.latest_confirmed_low == 98.0
    assert structure.range_atr is not None


def test_prior_day_and_week_levels_require_complete_utc_buckets():
    index = pd.date_range("2026-12-15T00:00:00Z", periods=14 * 24, freq="1h")
    close = np.full(len(index), 100.0)
    high = np.full(len(index), 101.0)
    low = np.full(len(index), 99.0)
    high[13 * 24 + 4] = 103.0
    low[13 * 24 + 7] = 97.0
    frame = _frame(index, close, high=high, low=low)

    zones = detect_liquidity_zones(frame, symbol="BTC/USDT:USDT")

    kinds = {zone.kind for zone in zones}
    assert {"previous_day_high", "previous_day_low",
            "previous_week_high", "previous_week_low"} <= kinds
    day_high = next(zone for zone in zones if zone.kind == "previous_day_high")
    assert day_high.confirmed_at == pd.Timestamp("2026-12-29T00:00:00Z")
    assert day_high.upper > 103.0

    incomplete = frame.drop(index[8 * 24 + 3])
    incomplete_kinds = {zone.kind for zone in detect_liquidity_zones(incomplete)}
    assert "previous_day_high" in incomplete_kinds
    assert "previous_week_high" not in incomplete_kinds


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
def test_sweep_reversal_engine_has_mirrored_long_and_short_rules(monkeypatch, side):
    monkeypatch.setattr(Indicators, "atr", staticmethod(
        lambda high, low, close, n: pd.Series(2.0, index=close.index)))
    strategy = LiquiditySweepReversalStrategy(BotConfig())
    context = _context(side, engine="sweep")
    setup = strategy._analyze_context(context)
    assert setup.signal == (Signal.LONG if side > 0 else Signal.SHORT)
    assert setup.strategy_name == "liquidity_sweep_reversal"
    assert setup.confidence == 0.50  # fixed ranking score, never a calibrated probability
    assert setup.metadata["engine"] == "liquidity_sweep_reversal"
    assert setup.metadata["setup_zone_kind"]
    assert setup.metadata["target_zone_id"]
    assert set(setup.metadata["forecast_features"]) == (
        set(ENGINE_FEATURES["liquidity_sweep_reversal"]) - {"estimated_cost_bps"})
    assert setup.metadata["forecast_feature_time"] == context.five.index[-1].isoformat()
    assert np.isfinite(list(setup.metadata["forecast_features"].values())).all()
    if side > 0:
        assert setup.stop_loss < setup.entry_price < setup.take_profit
    else:
        assert setup.take_profit < setup.entry_price < setup.stop_loss


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
def test_breakout_retest_engine_has_mirrored_long_and_short_rules(monkeypatch, side):
    monkeypatch.setattr(Indicators, "atr", staticmethod(
        lambda high, low, close, n: pd.Series(2.0, index=close.index)))
    strategy = BreakoutRetestContinuationStrategy(BotConfig())
    context = _context(side, engine="breakout")
    setup = strategy._analyze_context(context)
    assert setup.signal == (Signal.LONG if side > 0 else Signal.SHORT)
    assert setup.strategy_name == "breakout_retest_continuation"
    assert setup.confidence == 0.50
    assert setup.metadata["engine"] == "breakout_retest_continuation"
    assert setup.metadata["setup_zone_id"]
    assert set(setup.metadata["forecast_features"]) == (
        set(ENGINE_FEATURES["breakout_retest_continuation"]) - {"estimated_cost_bps"})
    assert setup.metadata["forecast_feature_time"] == context.five.index[-1].isoformat()
    assert np.isfinite(list(setup.metadata["forecast_features"].values())).all()
    if side > 0:
        assert setup.stop_loss < setup.entry_price < setup.take_profit
    else:
        assert setup.take_profit < setup.entry_price < setup.stop_loss


def test_both_engines_are_registered_as_independent_paper_strategies():
    cfg = BotConfig()
    cfg.strategy.active_strategy = "liquidity_sweep_reversal"
    assert isinstance(get_strategy(cfg), LiquiditySweepReversalStrategy)
    cfg.strategy.active_strategy = "breakout_retest_continuation"
    assert isinstance(get_strategy(cfg), BreakoutRetestContinuationStrategy)
    assert "liquidity_sweep_reversal" in STRATEGIES
    assert "breakout_retest_continuation" in STRATEGIES
    assert is_timeframe_compatible("liquidity_sweep_reversal", "5m")
    assert not is_timeframe_compatible("liquidity_sweep_reversal", "1h")


@pytest.mark.parametrize("strategy", [
    LiquiditySweepReversalStrategy, BreakoutRetestContinuationStrategy,
])
def test_dual_liquidity_engines_reject_live_mode(strategy):
    cfg = BotConfig()
    cfg.mode = "live"
    with pytest.raises(ValueError, match="paper-only"):
        strategy(cfg)
