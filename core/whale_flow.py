"""Clean whale-flow provider interface (research/offline; no live network calls).

The existing research model only defines ``WhaleFlow.signal(symbol, ts)`` and a
neutral stub. This module adds a small explicit interface that also reports
availability, staleness and errors so a missing feed is never confused with a
real neutral score.

Nothing here talks to a wallet, exchange, or the network. ``NeutralWhaleProvider``
is the default. ``VolumeShockWhaleProvider`` is an offline proxy built from
completed hourly exchange volume; it is NOT wallet or on-chain flow. All
providers are point-in-time: no observation after the decision timestamp is
ever returned, and stale observations are reported as unavailable.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

STATUS_AVAILABLE = "available"
STATUS_UNAVAILABLE = "unavailable"
STATUS_STALE = "stale"
STATUS_INVALID = "invalid"
STATUS_ERROR = "error"


def _normalize_ts(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError("timestamp is missing or invalid")
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.as_unit("ns")


@dataclass(frozen=True)
class WhaleSignal:
    """One point-in-time provider result. ``value`` is None unless available."""
    symbol: str
    ts: pd.Timestamp
    value: float | None
    status: str
    source: str
    reason: str = ""

    def __post_init__(self):
        if self.status == STATUS_AVAILABLE:
            if (self.value is None or not math.isfinite(float(self.value))
                    or abs(float(self.value)) > 1.0):
                raise ValueError("available whale signals need a finite value in [-1, 1]")


class WhaleFlowProvider(ABC):
    """Explicit provider base class. Subclasses implement ``signal_detail``."""
    name = "base"

    @abstractmethod
    def signal_detail(self, symbol: str, ts) -> WhaleSignal:
        """Return a point-in-time signal; never read data after ``ts``."""

    def signal(self, symbol: str, ts):
        """Legacy-compatible convenience: float in [-1, 1] or None."""
        try:
            return self.signal_detail(symbol, ts).value
        except Exception:
            return None

    def available_symbols(self) -> frozenset[str]:
        return frozenset()


def provider_coverage(provider: WhaleFlowProvider, symbols: Iterable[str], start, end,
                      freq: str = "1h") -> dict:
    """Count provider statuses over timestamps in [start, end)."""
    stamps = pd.date_range(_normalize_ts(start), _normalize_ts(end), freq=freq, inclusive="left")
    out = {}
    for symbol in symbols:
        counts = {STATUS_AVAILABLE: 0, STATUS_UNAVAILABLE: 0, STATUS_STALE: 0,
                  STATUS_INVALID: 0, STATUS_ERROR: 0}
        for ts in stamps:
            try:
                status = provider.signal_detail(symbol, ts).status
            except Exception:
                status = STATUS_ERROR
            if status not in counts:
                status = STATUS_INVALID
            counts[status] += 1
        total = len(stamps)
        counts["total"] = total
        counts["coverage_pct"] = (100.0 * counts[STATUS_AVAILABLE] / total) if total else 0.0
        out[symbol] = counts
    return out


class NeutralWhaleProvider(WhaleFlowProvider):
    """Default: no data, always unavailable, never mistaken for a zero score."""
    name = "neutral"

    def signal_detail(self, symbol: str, ts) -> WhaleSignal:
        return WhaleSignal(str(symbol), _normalize_ts(ts), None, STATUS_UNAVAILABLE,
                           self.name, "neutral_stub_no_feed")


class StaticWhaleProvider(WhaleFlowProvider):
    """In-memory provider for tests/research.

    ``scores`` maps symbol -> mapping or Series of decision timestamp -> score
    in [-1, 1]. With ``max_age`` the latest observation at or before ``ts`` is
    carried forward only while its age is <= max_age; otherwise it is stale.
    Without ``max_age`` only an exact timestamp match is available.
    """
    name = "static"

    def __init__(self, scores: Mapping[str, Mapping | pd.Series], *,
                 max_age: str | pd.Timedelta | None = None, source: str | None = None):
        self.name = source or self.name
        self.max_age = None if max_age is None else pd.Timedelta(max_age)
        if self.max_age is not None and self.max_age < pd.Timedelta(0):
            raise ValueError("max_age must be non-negative")
        self._series: dict[str, pd.Series] = {}
        for symbol, raw in scores.items():
            if isinstance(raw, pd.Series):
                items = raw.items()
            elif isinstance(raw, Mapping):
                items = raw.items()
            else:
                raise TypeError(f"scores for {symbol!r} must be a mapping or Series")
            cleaned: dict[pd.Timestamp, float] = {}
            for ts_raw, value in items:
                ts = _normalize_ts(ts_raw)
                if value is None or isinstance(value, bool):
                    continue
                number = float(value)
                if not math.isfinite(number) or abs(number) > 1.0:
                    raise ValueError(f"score for {symbol!r} at {ts} must be in [-1, 1]")
                cleaned[ts] = number
            if cleaned:
                series = pd.Series(cleaned, dtype=float).sort_index()
                series = series[~series.index.duplicated(keep="last")]
                self._series[str(symbol)] = series

    def available_symbols(self) -> frozenset[str]:
        return frozenset(self._series)

    def signal_detail(self, symbol: str, ts) -> WhaleSignal:
        symbol = str(symbol)
        ts = _normalize_ts(ts)
        series = self._series.get(symbol)
        if series is None or series.empty:
            return WhaleSignal(symbol, ts, None, STATUS_UNAVAILABLE, self.name, "no_scores_for_symbol")
        if ts < series.index[0]:
            return WhaleSignal(symbol, ts, None, STATUS_UNAVAILABLE, self.name,
                               "no_observation_at_or_before_ts")
        if ts in series.index:
            return WhaleSignal(symbol, ts, float(series.loc[ts]), STATUS_AVAILABLE, self.name)
        past = series.loc[series.index <= ts]
        if past.empty:
            return WhaleSignal(symbol, ts, None, STATUS_UNAVAILABLE, self.name,
                               "no_observation_at_or_before_ts")
        observed = pd.Timestamp(past.index[-1])
        age = ts - observed
        if self.max_age is not None and age <= self.max_age:
            return WhaleSignal(symbol, ts, float(past.iloc[-1]), STATUS_AVAILABLE, self.name,
                               "carried_forward")
        return WhaleSignal(symbol, ts, None, STATUS_STALE, self.name,
                           "no_current_observation" if self.max_age is not None
                           else "no_exact_timestamp_match")


class LegacyWhaleFlowProvider(WhaleFlowProvider):
    """Adapter for objects exposing the old ``signal(symbol, ts) -> float|None``."""
    name = "legacy"

    def __init__(self, legacy, source: str | None = None):
        self.legacy = legacy
        self.name = source or type(legacy).__name__

    def signal_detail(self, symbol: str, ts) -> WhaleSignal:
        ts = _normalize_ts(ts)
        try:
            raw = self.legacy.signal(str(symbol), ts)
        except Exception as exc:
            return WhaleSignal(str(symbol), ts, None, STATUS_ERROR, self.name,
                               f"{type(exc).__name__}: {str(exc)[:120]}")
        if raw is None:
            return WhaleSignal(str(symbol), ts, None, STATUS_UNAVAILABLE, self.name, "none")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return WhaleSignal(str(symbol), ts, None, STATUS_INVALID, self.name, "non_numeric")
        if not math.isfinite(value) or abs(value) > 1.0:
            return WhaleSignal(str(symbol), ts, None, STATUS_INVALID, self.name, "out_of_range")
        return WhaleSignal(str(symbol), ts, value, STATUS_AVAILABLE, self.name)


def volume_shock_scores(df5: pd.DataFrame, baseline_hours: int = 168, z_min: float = 2.0,
                        z_cap: float = 6.0, min_baseline: int = 48, *,
                        dropna: bool = True) -> pd.Series:
    """Lookahead-safe hourly volume-shock proxy, indexed by hour END time.

    A complete hour has 12 contiguous 5m bars. Its volume z-score compares with
    the PREVIOUS ``baseline_hours`` complete hours (current hour excluded).
    Score = sign(hour return) * clip((z - z_min)/(z_cap - z_min), 0, 1). It is
    an exchange-volume proxy, not wallet/on-chain flow.
    """
    if not (0 < z_min < z_cap):
        raise ValueError("need 0 < z_min < z_cap")
    if baseline_hours < 1 or min_baseline < 1:
        raise ValueError("baseline_hours and min_baseline must be positive")
    idx = pd.DatetimeIndex(df5.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    data = df5[["open", "close", "volume"]].astype(float).copy()
    data.index = idx
    data = data[~data.index.duplicated(keep="last")].sort_index()
    valid = (np.isfinite(data).all(axis=1) & (data["open"] > 0)
             & (data["close"] > 0) & (data["volume"] >= 0))
    data = data.loc[valid]
    if data.empty:
        return pd.Series(dtype=float)
    hour_start = data.index.floor("1h")
    data_ns = data.index.as_unit("ns")
    hour_start = data_ns.floor("1h")
    grouped = data.groupby(hour_start)
    count = grouped["volume"].count()
    volume = grouped["volume"].sum()
    first_open = grouped["open"].first()
    last_close = grouped["close"].last()
    # Complete hour = 12 unique 5m grid points spanning offset 0..55 minutes.
    step_ns = pd.Timedelta("5min").value
    offset_ns = data_ns.asi8 - hour_start.asi8
    offset_series = pd.Series(offset_ns, index=hour_start)
    on_grid = pd.Series(offset_ns % step_ns == 0, index=hour_start).groupby(level=0).all()
    complete = (count == 12) & on_grid & (offset_series.groupby(level=0).min() == 0) \
        & (offset_series.groupby(level=0).max() == 11 * step_ns)
    volume = volume[complete]
    first_open = first_open[complete]
    last_close = last_close[complete]
    rolling = volume.rolling(baseline_hours, min_periods=min_baseline)
    mean, std = rolling.mean().shift(1), rolling.std().shift(1)
    z = (volume - mean) / std.where(std > 0)
    direction = np.sign(last_close / first_open - 1.0)
    strength = ((z - z_min) / (z_cap - z_min)).clip(lower=0.0, upper=1.0)
    score = (direction * strength).where(z.notna())
    score.index = score.index + pd.Timedelta("1h")       # keyed by the hour's END time
    return score.dropna() if dropna else score


class VolumeShockWhaleProvider(WhaleFlowProvider):
    """Offline provider built from pre-loaded 5m frames (funded research only)."""
    name = "volume_shock"

    def __init__(self, frames: Mapping[str, pd.DataFrame], baseline_hours: int = 168,
                 z_min: float = 2.0, z_cap: float = 6.0, min_baseline: int = 48):
        self._scores = {
            str(symbol): volume_shock_scores(df, baseline_hours, z_min, z_cap, min_baseline)
            for symbol, df in frames.items()
        }

    def available_symbols(self) -> frozenset[str]:
        return frozenset(sym for sym, series in self._scores.items() if not series.empty)

    def signal_detail(self, symbol: str, ts) -> WhaleSignal:
        symbol = str(symbol)
        ts = _normalize_ts(ts)
        series = self._scores.get(symbol)
        if series is None:
            return WhaleSignal(symbol, ts, None, STATUS_UNAVAILABLE, self.name, "unknown_symbol")
        if ts not in series.index:
            return WhaleSignal(symbol, ts, None, STATUS_UNAVAILABLE, self.name,
                               "no_completed_hour_or_baseline")
        value = series.loc[ts]
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float("nan")
        if not math.isfinite(number):
            return WhaleSignal(symbol, ts, None, STATUS_INVALID, self.name, "non_finite_score")
        return WhaleSignal(symbol, ts, number, STATUS_AVAILABLE, self.name)
