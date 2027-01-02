"""Deterministic, paper-only liquidity-sweep and breakout/retest engines.

These rules use completed candles only and return a ranking score, not a win
probability. Both engines share causal 1h swing-zone detection while keeping
their entry rules and strategy identities separate.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from core.indicators import Indicators
from core.strategies import BaseStrategy, Signal, TradeSetup, completed_bars

OHLCV = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class LiquidityZone:
    zone_id: str
    symbol: str
    timeframe: str
    side: str
    lower: float
    upper: float
    created_at: pd.Timestamp
    confirmed_at: pd.Timestamp
    touches: int
    zone_age_bars: int
    previous_sweep_count: int
    invalidated: bool
    importance: float
    width_atr: float
    kind: str = "confirmed_swing_cluster"


@dataclass(frozen=True)
class MarketStructure:
    """Causal swing structure known at the close of the supplied frame."""
    higher_highs: bool
    higher_lows: bool
    lower_highs: bool
    lower_lows: bool
    direction: int
    latest_confirmed_high: float | None
    latest_confirmed_low: float | None
    bullish_break: bool
    bearish_break: bool
    range_high: float
    range_low: float
    range_atr: float | None


@dataclass(frozen=True)
class MarketContext:
    five: pd.DataFrame
    fifteen: pd.DataFrame
    one_hour: pd.DataFrame
    four_hour: pd.DataFrame
    trend: int
    zones: tuple[LiquidityZone, ...]
    symbol: str


def _validated_ohlcv(frame: pd.DataFrame) -> pd.DataFrame | None:
    if (not isinstance(frame, pd.DataFrame) or frame.empty or
            not isinstance(frame.index, pd.DatetimeIndex) or
            any(column not in frame.columns for column in OHLCV)):
        return None
    idx = frame.index
    if idx.isna().any() or idx.has_duplicates or not idx.is_monotonic_increasing:
        return None
    values = frame.loc[:, OHLCV].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        return None
    o, h, low, close, volume = (values[key].to_numpy(dtype=float) for key in OHLCV)
    if ((o <= 0).any() or (h <= 0).any() or (low <= 0).any() or (close <= 0).any() or
            (volume < 0).any() or (h < low).any() or (h < np.maximum(o, close)).any() or
            (low > np.minimum(o, close)).any()):
        return None
    clean = values.copy()
    clean.index = idx
    return clean


def confirmed_swings(frame: pd.DataFrame, *, left: int = 2, right: int = 2
                     ) -> tuple[tuple[int, float, str], ...]:
    """Return pivots whose right-side confirmation bars are already complete."""
    clean = _validated_ohlcv(frame)
    if clean is None or left < 1 or right < 1 or len(clean) < left + right + 1:
        return ()
    highs = clean["high"].to_numpy(dtype=float)
    lows = clean["low"].to_numpy(dtype=float)
    swings: list[tuple[int, float, str]] = []
    for i in range(left, len(clean) - right):
        if highs[i] > np.max(highs[i - left:i]) and highs[i] >= np.max(highs[i + 1:i + right + 1]):
            swings.append((i, float(highs[i]), "resistance"))
        if lows[i] < np.min(lows[i - left:i]) and lows[i] <= np.min(lows[i + 1:i + right + 1]):
            swings.append((i, float(lows[i]), "support"))
    return tuple(swings)


def market_structure(frame: pd.DataFrame, *, left: int = 2, right: int = 2,
                     range_bars: int = 20) -> MarketStructure | None:
    """Summarize confirmed swings and breaks using completed bars only.

    A break is evaluated on the final completed candle against pivots confirmed
    before that candle. The returned range is descriptive, not a trade signal.
    """
    clean = _validated_ohlcv(frame)
    if clean is None or len(clean) < max(left + right + 3, range_bars):
        return None
    prior = clean.iloc[:-1]
    pivots = confirmed_swings(prior, left=left, right=right)
    highs = [value for _, value, side in pivots if side == "resistance"]
    lows = [value for _, value, side in pivots if side == "support"]
    hh = len(highs) >= 2 and highs[-1] > highs[-2]
    lh = len(highs) >= 2 and highs[-1] < highs[-2]
    hl = len(lows) >= 2 and lows[-1] > lows[-2]
    ll = len(lows) >= 2 and lows[-1] < lows[-2]
    direction = 1 if hh and hl else -1 if lh and ll else 0
    last_close = float(clean["close"].iloc[-1])
    latest_high = highs[-1] if highs else None
    latest_low = lows[-1] if lows else None
    atr = float(Indicators.atr(clean["high"], clean["low"], clean["close"], 14).iloc[-1])
    recent = clean.iloc[-range_bars:]
    range_high = float(recent["high"].max())
    range_low = float(recent["low"].min())
    range_atr = ((range_high - range_low) / atr
                 if math.isfinite(atr) and atr > 0 else None)
    return MarketStructure(
        higher_highs=bool(hh), higher_lows=bool(hl), lower_highs=bool(lh),
        lower_lows=bool(ll), direction=direction,
        latest_confirmed_high=latest_high, latest_confirmed_low=latest_low,
        bullish_break=latest_high is not None and last_close > latest_high,
        bearish_break=latest_low is not None and last_close < latest_low,
        range_high=range_high, range_low=range_low, range_atr=range_atr,
    )


def _reference_zone(*, symbol, timeframe, side, level, created_at, confirmed_at,
                    kind, atr, price, clean):
    half_width = max(0.10 * atr, price * 0.00025)
    lower, upper = float(level) - half_width, float(level) + half_width
    confirmed_at = pd.Timestamp(confirmed_at)
    observed = clean.loc[clean.index > confirmed_at]
    touches = sweeps = streak = 0
    invalidated = False
    for row in observed.itertuples():
        touches += int(float(row.high) >= lower and float(row.low) <= upper)
        if side == "support":
            swept = float(row.low) < lower and float(row.close) > upper
            broken = float(row.close) < lower
        else:
            swept = float(row.high) > upper and float(row.close) < lower
            broken = float(row.close) > upper
        sweeps += int(swept)
        streak = streak + 1 if broken else 0
        invalidated |= streak >= 2
    return LiquidityZone(
        zone_id=f"{symbol}:{timeframe}:{kind}:{side}:{pd.Timestamp(created_at).isoformat()}",
        symbol=symbol, timeframe=timeframe, side=side, lower=lower, upper=upper,
        created_at=pd.Timestamp(created_at), confirmed_at=confirmed_at,
        touches=touches, zone_age_bars=len(observed), previous_sweep_count=sweeps,
        invalidated=invalidated, importance=1.0 + min(touches, 8) * 0.10,
        width_atr=(upper - lower) / atr, kind=kind,
    )


def _completed_reference_levels(clean, *, symbol, timeframe, atr, price):
    """Return prior complete UTC day/week levels; incomplete source buckets fail closed."""
    hourly = pd.Timedelta(hours=1)
    index = clean.index
    utc_index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    asof = utc_index[-1] + hourly
    rows = clean.copy()
    rows.index = utc_index
    current_day = asof.normalize()
    day_start = current_day - pd.Timedelta(days=1)
    day_rows = rows.loc[(rows.index >= day_start) & (rows.index < current_day)]
    current_week = current_day - pd.Timedelta(days=current_day.weekday())
    week_start = current_week - pd.Timedelta(days=7)
    week_rows = rows.loc[(rows.index >= week_start) & (rows.index < current_week)]
    levels = []
    expected_day = pd.date_range(day_start, current_day, freq="1h", inclusive="left")
    if day_rows.index.equals(expected_day):
        for column, side, kind in (("high", "resistance", "previous_day_high"),
                                   ("low", "support", "previous_day_low")):
            level = float(day_rows[column].max() if column == "high" else day_rows[column].min())
            levels.append(_reference_zone(
                symbol=symbol, timeframe=timeframe, side=side, level=level,
                created_at=day_start, confirmed_at=current_day, kind=kind,
                atr=atr, price=price, clean=rows,
            ))
    expected_week = pd.date_range(week_start, current_week, freq="1h", inclusive="left")
    if week_rows.index.equals(expected_week):
        for column, side, kind in (("high", "resistance", "previous_week_high"),
                                   ("low", "support", "previous_week_low")):
            level = float(week_rows[column].max() if column == "high" else week_rows[column].min())
            levels.append(_reference_zone(
                symbol=symbol, timeframe=timeframe, side=side, level=level,
                created_at=week_start, confirmed_at=current_week, kind=kind,
                atr=atr, price=price, clean=rows,
            ))
    return levels


def detect_liquidity_zones(frame: pd.DataFrame, *, timeframe: str = "1h",
                           symbol: str = "unknown", lookback: int = 250,
                           left: int = 2, right: int = 2) -> tuple[LiquidityZone, ...]:
    """Build estimated zones from confirmed swing clusters; OHLCV is not order data."""
    clean = _validated_ohlcv(frame)
    if clean is None or lookback < left + right + 1:
        return ()
    clean = clean.iloc[-lookback:]
    if len(clean) < left + right + 1:
        return ()
    atr_series = Indicators.atr(clean["high"], clean["low"], clean["close"], 14)
    atr = float(atr_series.iloc[-1]) if len(atr_series) else math.nan
    price = float(clean["close"].iloc[-1])
    if not math.isfinite(atr) or atr <= 0 or not math.isfinite(price) or price <= 0:
        return ()
    cluster_tolerance = max(0.25 * atr, price * 0.001)
    half_width = max(0.10 * atr, price * 0.00025)
    grouped: dict[str, list[list[tuple[int, float]]]] = {"support": [], "resistance": []}
    for index, level, side in confirmed_swings(clean, left=left, right=right):
        matching = next((cluster for cluster in grouped[side]
                         if abs(float(np.median([item[1] for item in cluster])) - level)
                         <= cluster_tolerance), None)
        if matching is None:
            grouped[side].append([(index, level)])
        else:
            matching.append((index, level))

    zones: list[LiquidityZone] = []
    for side, clusters in grouped.items():
        for cluster in clusters:
            level = float(np.median([item[1] for item in cluster]))
            lower, upper = level - half_width, level + half_width
            first_pivot = min(item[0] for item in cluster)
            last_pivot = max(item[0] for item in cluster)
            confirmation_index = min(last_pivot + right, len(clean) - 1)
            observed = clean.iloc[confirmation_index + 1:]
            touches = 0
            sweeps = 0
            invalidation_streak = 0
            invalidated = False
            for row in observed.itertuples():
                overlaps = float(row.high) >= lower and float(row.low) <= upper
                if overlaps:
                    touches += 1
                if side == "support":
                    swept = float(row.low) < lower and float(row.close) > upper
                    broken = float(row.close) < lower
                else:
                    swept = float(row.high) > upper and float(row.close) < lower
                    broken = float(row.close) > upper
                sweeps += int(swept)
                invalidation_streak = invalidation_streak + 1 if broken else 0
                if invalidation_streak >= 2:
                    invalidated = True
            created_at = pd.Timestamp(clean.index[first_pivot])
            confirmed_at = pd.Timestamp(clean.index[confirmation_index]) + pd.Timedelta(hours=1)
            zone_id = f"{symbol}:{timeframe}:{side}:{created_at.isoformat()}"
            age = len(clean) - 1 - confirmation_index
            width_atr = (upper - lower) / atr
            importance = 1.0 + 0.25 * min(len(cluster) - 1, 8) + 0.10 * min(touches, 8)
            zones.append(LiquidityZone(
                zone_id=zone_id, symbol=symbol, timeframe=timeframe, side=side,
                lower=lower, upper=upper, created_at=created_at,
                confirmed_at=confirmed_at, touches=touches, zone_age_bars=age,
                previous_sweep_count=sweeps, invalidated=invalidated,
                importance=importance, width_atr=width_atr,
                kind=("equal_highs" if side == "resistance" else "equal_lows")
                if len(cluster) > 1 else ("confirmed_swing_high" if side == "resistance"
                                          else "confirmed_swing_low"),
            ))
    zones.extend(_completed_reference_levels(clean, symbol=symbol, timeframe=timeframe,
                                             atr=atr, price=price))
    zones.sort(key=lambda zone: (zone.invalidated, -zone.importance, zone.confirmed_at))
    return tuple(zones)


def _trend_direction(frame: pd.DataFrame) -> int:
    if len(frame) < 25:
        return 0
    ema = Indicators.ema(frame["close"], 20)
    current, prior = float(ema.iloc[-1]), float(ema.iloc[-4])
    close = float(frame["close"].iloc[-1])
    if not np.isfinite([current, prior, close]).all():
        return 0
    if close > current and current > prior:
        return 1
    if close < current and current < prior:
        return -1
    return 0


class _DualLiquidityStrategy(BaseStrategy):
    """Shared completed-bar context and cost-aware structural target helpers."""
    # 1,440 five-minute bars provide 30 completed 4h bars for the initial regime.
    lookback_bars = 1440
    MIN_1H_BARS = 50
    MIN_4H_BARS = 25
    MIN_15M_BARS = 24
    MIN_STOP_ATR = 0.10
    MAX_STOP_ATR = 2.50
    MIN_GROSS_RR = 1.50
    STOP_BUFFER_ATR = 0.15

    def __init__(self, config):
        super().__init__(config)
        self.name = type(self).name
        if getattr(config, "mode", "paper") != "paper":
            raise ValueError(f"{self.name} is paper-only")

    def analyze(self, df: pd.DataFrame) -> TradeSetup:
        return self.analyze_for_symbol(df, "unknown")

    def analyze_for_symbol(self, df: pd.DataFrame, symbol: str) -> TradeSetup:
        context, reason = self._context(df, symbol)
        if context is None:
            return self._hold(reason)
        return self._analyze_context(context)

    def _hold(self, reason: str) -> TradeSetup:
        return TradeSetup(Signal.HOLD, strategy_name=self.name,
                          diagnostic_reason=reason)

    def _context(self, df: pd.DataFrame, symbol: str) -> tuple[MarketContext | None, str]:
        five = _validated_ohlcv(df)
        if five is None:
            return None, "invalid_or_missing_5m_ohlcv"
        fifteen = completed_bars(five, "15min", 15)
        one_hour = completed_bars(five, "1h", 60)
        four_hour = completed_bars(five, "4h", 240)
        if len(fifteen) < self.MIN_15M_BARS:
            return None, "insufficient_completed_15m_bars"
        if len(one_hour) < self.MIN_1H_BARS:
            return None, "insufficient_completed_1h_bars"
        if len(four_hour) < self.MIN_4H_BARS:
            return None, "insufficient_completed_4h_bars"
        trend = _trend_direction(four_hour)
        if not trend:
            return None, "no_directional_4h_regime"
        zones = detect_liquidity_zones(one_hour, timeframe="1h", symbol=symbol)
        if not zones:
            return None, "no_confirmed_1h_liquidity_zones"
        return MarketContext(five, fifteen, one_hour, four_hour, trend, zones, symbol), ""

    @staticmethod
    def _fresh_zones(context: MarketContext, side: str) -> list[LiquidityZone]:
        decision_time = pd.Timestamp(context.fifteen.index[-1])
        return [zone for zone in context.zones
                if zone.side == side and not zone.invalidated and
                zone.confirmed_at <= decision_time]

    def _target_and_setup(self, context: MarketContext, *, side: int,
                          entry: float, stop: float, setup_zone: LiquidityZone,
                          reason_prefix: str = "",
                          forecast_features: dict | None = None) -> TradeSetup:
        opposing_side = "resistance" if side > 0 else "support"
        candidates = [zone for zone in self._fresh_zones(context, opposing_side)
                      if (zone.lower > entry if side > 0 else zone.upper < entry)]
        if not candidates:
            return self._hold(f"{reason_prefix}no_confirmed_opposing_liquidity_target")
        target_zone = min(candidates, key=lambda zone: zone.lower - entry if side > 0
                          else entry - zone.upper)
        target = target_zone.lower if side > 0 else target_zone.upper
        risk = abs(entry - stop)
        reward = abs(target - entry)
        if (not np.isfinite([entry, stop, target, risk, reward]).all() or
                entry <= 0 or risk <= 0 or reward <= 0):
            return self._hold(f"{reason_prefix}invalid_structural_levels")
        if reward / risk < self.MIN_GROSS_RR:
            return self._hold(f"{reason_prefix}insufficient_structural_reward_risk")
        signal = Signal.LONG if side > 0 else Signal.SHORT
        base_features = dict(forecast_features or {})
        atr_price = float(base_features.pop("atr_price", float("nan")))
        if not math.isfinite(atr_price) or atr_price <= 0:
            return self._hold(f"{reason_prefix}invalid_forecast_atr")
        base_features.update({
            "trend_alignment": 1.0,
            "zone_importance": float(setup_zone.importance),
            "atr_pct": atr_price / entry,
            "target_distance_atr": reward / atr_price,
            "stop_distance_atr": risk / atr_price,
        })
        return TradeSetup(
            signal, entry, stop, target, 0.50, self.name,
            metadata={"engine": self.name, "symbol": context.symbol,
                      "direction": "LONG" if side > 0 else "SHORT",
                      "setup_zone_id": setup_zone.zone_id,
                      "setup_zone_kind": setup_zone.kind,
                      "target_zone_id": target_zone.zone_id,
                      "target_zone_kind": target_zone.kind,
                      "trend_4h": context.trend,
                      "gross_reward_risk": reward / risk,
                      "forecast_feature_time": context.five.index[-1].isoformat(),
                      "forecast_features": base_features},
        )


class LiquiditySweepReversalStrategy(_DualLiquidityStrategy):
    """Failed-breakout reversal: established 1h zone, 15m sweep/reclaim, 5m shift."""
    name = "liquidity_sweep_reversal"
    MIN_SWEEP_DEPTH_ATR = 0.10
    MAX_SWEEP_DEPTH_ATR = 1.50

    def _analyze_context(self, context: MarketContext) -> TradeSetup:
        side = context.trend
        if side == 0:
            return self._hold("no_directional_4h_regime")
        five, fifteen = context.five, context.fifteen
        last15 = fifteen.iloc[-1]
        prior_close = float(fifteen["close"].iloc[-2])
        atr15 = float(Indicators.atr(fifteen["high"], fifteen["low"],
                                    fifteen["close"], 14).iloc[-1])
        if not math.isfinite(atr15) or atr15 <= 0:
            return self._hold("invalid_15m_atr")
        zone_side = "support" if side > 0 else "resistance"
        zones = self._fresh_zones(context, zone_side)
        if side > 0:
            zones = [zone for zone in zones if zone.lower <= prior_close + 2 * atr15]
        else:
            zones = [zone for zone in zones if zone.upper >= prior_close - 2 * atr15]
        if not zones:
            return self._hold(f"no_confirmed_1h_{zone_side}_zone")
        zone = min(zones, key=lambda item: abs(prior_close - (item.lower + item.upper) / 2))
        sweep_low, sweep_high = float(last15["low"]), float(last15["high"])
        close = float(last15["close"])
        if side > 0:
            depth = zone.lower - sweep_low
            swept = sweep_low < zone.lower and close > zone.upper
        else:
            depth = sweep_high - zone.upper
            swept = sweep_high > zone.upper and close < zone.lower
        if not swept:
            return self._hold("no_15m_sweep_and_reclaim")
        if not self.MIN_SWEEP_DEPTH_ATR <= depth / atr15 <= self.MAX_SWEEP_DEPTH_ATR:
            return self._hold("15m_sweep_depth_outside_atr_band")
        structure = market_structure(fifteen)
        if structure is None:
            return self._hold("no_confirmed_15m_structure_level")
        structure_break = structure.bullish_break if side > 0 else structure.bearish_break
        if not structure_break:
            return self._hold("no_15m_market_structure_shift")
        if len(five) < 2:
            return self._hold("insufficient_5m_entry_bars")
        prev5, last5 = five.iloc[-2], five.iloc[-1]
        entry = float(last5["close"])
        confirmed = (float(last5["close"]) > float(last5["open"]) and
                     float(last5["close"]) > float(prev5["high"])) if side > 0 else (
                     float(last5["close"]) < float(last5["open"]) and
                     float(last5["close"]) < float(prev5["low"]))
        if not confirmed:
            return self._hold("no_5m_reversal_entry_confirmation")
        stop = (sweep_low - self.STOP_BUFFER_ATR * atr15 if side > 0 else
                sweep_high + self.STOP_BUFFER_ATR * atr15)
        stop_distance_atr = abs(entry - stop) / atr15
        if not self.MIN_STOP_ATR <= stop_distance_atr <= self.MAX_STOP_ATR:
            return self._hold("sweep_stop_distance_outside_atr_band")
        prior_volume = five["volume"].iloc[-21:-1].to_numpy(dtype=float)
        volume_mean = float(np.mean(prior_volume)) if len(prior_volume) == 20 else float("nan")
        relative_volume = (float(five["volume"].iloc[-1]) / volume_mean
                           if math.isfinite(volume_mean) and volume_mean > 0 else float("nan"))
        return self._target_and_setup(context, side=side, entry=entry, stop=stop,
                                      setup_zone=zone,
                                      reason_prefix="sweep_",
                                      forecast_features={
                                          "atr_price": atr15,
                                          "sweep_depth_atr": depth / atr15,
                                          "structure_shift_atr": (abs(close - zone.lower) if side > 0
                                                                  else abs(close - zone.upper)) / atr15,
                                          "relative_volume": relative_volume,
                                      })


class BreakoutRetestContinuationStrategy(_DualLiquidityStrategy):
    """Acceptance beyond a confirmed 1h zone followed by 15m retest and 5m continuation."""
    name = "breakout_retest_continuation"
    RETEST_WINDOW_15M = 8
    MIN_BREAKOUT_BODY_FRACTION = 0.55
    MIN_BREAKOUT_VOLUME_RATIO = 1.20
    MAX_RETEST_DEPTH_ATR = 0.50

    def _breakout_index(self, frame: pd.DataFrame, zone: LiquidityZone,
                        side: int) -> int | None:
        if len(frame) < 22:
            return None
        start = max(20, len(frame) - self.RETEST_WINDOW_15M - 2)
        closes = frame["close"].to_numpy(dtype=float)
        opens = frame["open"].to_numpy(dtype=float)
        highs = frame["high"].to_numpy(dtype=float)
        lows = frame["low"].to_numpy(dtype=float)
        volumes = frame["volume"].to_numpy(dtype=float)
        accepted = None
        for i in range(start, len(frame) - 2):
            candle_range = highs[i] - lows[i]
            if candle_range <= 0:
                continue
            body_fraction = abs(closes[i] - opens[i]) / candle_range
            median_volume = float(np.median(volumes[i - 20:i]))
            if median_volume <= 0 or volumes[i] < self.MIN_BREAKOUT_VOLUME_RATIO * median_volume:
                continue
            if body_fraction < self.MIN_BREAKOUT_BODY_FRACTION:
                continue
            broke = (closes[i - 1] <= zone.upper < closes[i] and opens[i] < closes[i]) if side > 0 else (
                closes[i - 1] >= zone.lower > closes[i] and opens[i] > closes[i])
            accepted_after = (closes[i + 1] > zone.upper if side > 0 else
                              closes[i + 1] < zone.lower)
            if broke and accepted_after:
                accepted = i
        return accepted

    def _analyze_context(self, context: MarketContext) -> TradeSetup:
        side = context.trend
        if side == 0:
            return self._hold("no_directional_4h_regime")
        five, fifteen = context.five, context.fifteen
        last15 = fifteen.iloc[-1]
        atr15 = float(Indicators.atr(fifteen["high"], fifteen["low"],
                                    fifteen["close"], 14).iloc[-1])
        if not math.isfinite(atr15) or atr15 <= 0:
            return self._hold("invalid_15m_atr")
        zone_side = "resistance" if side > 0 else "support"
        zones = self._fresh_zones(context, zone_side)
        last_close = float(last15["close"])
        if side > 0:
            zones = [zone for zone in zones if zone.lower < last_close + 3 * atr15]
        else:
            zones = [zone for zone in zones if zone.upper > last_close - 3 * atr15]
        if not zones:
            return self._hold(f"no_confirmed_1h_{zone_side}_zone")
        zone_and_index = [(zone, self._breakout_index(fifteen, zone, side)) for zone in zones]
        eligible = [(zone, index) for zone, index in zone_and_index if index is not None]
        if not eligible:
            return self._hold("no_accepted_15m_breakout_in_retest_window")
        zone, breakout_index = max(eligible, key=lambda item: item[1])
        if len(fifteen) - 1 - breakout_index > self.RETEST_WINDOW_15M:
            return self._hold("breakout_retest_window_expired")
        closes_after = fifteen["close"].iloc[breakout_index + 1:].to_numpy(dtype=float)
        if side > 0:
            retest_ok = (float(last15["low"]) <= zone.upper + self.MAX_RETEST_DEPTH_ATR * atr15
                         and float(last15["low"]) >= zone.lower - 0.25 * atr15
                         and last_close >= zone.upper and bool((closes_after >= zone.lower).all()))
        else:
            retest_ok = (float(last15["high"]) >= zone.lower - self.MAX_RETEST_DEPTH_ATR * atr15
                         and float(last15["high"]) <= zone.upper + 0.25 * atr15
                         and last_close <= zone.lower and bool((closes_after <= zone.upper).all()))
        if not retest_ok:
            return self._hold("no_successful_15m_retest")
        if len(five) < 2:
            return self._hold("insufficient_5m_entry_bars")
        prev5, last5 = five.iloc[-2], five.iloc[-1]
        entry = float(last5["close"])
        confirmed = (entry > float(prev5["high"]) and entry > float(last5["open"])) if side > 0 else (
            entry < float(prev5["low"]) and entry < float(last5["open"]))
        if not confirmed:
            return self._hold("no_5m_continuation_entry_confirmation")
        retest_extreme = float(last15["low"] if side > 0 else last15["high"])
        stop = (retest_extreme - self.STOP_BUFFER_ATR * atr15 if side > 0 else
                retest_extreme + self.STOP_BUFFER_ATR * atr15)
        stop_distance_atr = abs(entry - stop) / atr15
        if not self.MIN_STOP_ATR <= stop_distance_atr <= self.MAX_STOP_ATR:
            return self._hold("retest_stop_distance_outside_atr_band")
        breakout = fifteen.iloc[breakout_index]
        breakout_range = float(breakout["high"] - breakout["low"])
        prior_volume = fifteen["volume"].iloc[breakout_index - 20:breakout_index].to_numpy(dtype=float)
        median_volume = float(np.median(prior_volume)) if len(prior_volume) == 20 else float("nan")
        relative_volume = (float(breakout["volume"]) / median_volume
                           if math.isfinite(median_volume) and median_volume > 0 else float("nan"))
        boundary = zone.upper if side > 0 else zone.lower
        if breakout_range <= 0:
            return self._hold("invalid_breakout_range")
        retest_depth_atr = (max(0.0, zone.upper - float(last15["low"])) if side > 0 else
                            max(0.0, float(last15["high"]) - zone.lower)) / atr15
        return self._target_and_setup(context, side=side, entry=entry, stop=stop,
                                      setup_zone=zone,
                                      reason_prefix="breakout_",
                                      forecast_features={
                                          "atr_price": atr15,
                                          "breakout_body_fraction": abs(float(breakout["close"] - breakout["open"])) / breakout_range,
                                          "breakout_distance_atr": abs(float(breakout["close"]) - boundary) / atr15,
                                          "relative_volume": relative_volume,
                                          "retest_depth_atr": retest_depth_atr,
                                          "time_to_retest_bars": float(len(fifteen) - 1 - breakout_index),
                                          "structure_shift_atr": abs(last_close - boundary) / atr15,
                                      })
