"""Strict bridge from completed 5m candles to completed 1h / 4h / 1D context.

This module is an isolated research/diagnostics helper. Nothing in the live
trading loop imports it yet, so enabling it cannot change a running strategy.

Rules (all fail closed):
  * Only base candles whose close time ``open + base_step`` is at or before
    ``asof`` may contribute. A still-forming candle is never read.
  * A higher-timeframe bar must sit on a fixed UTC boundary, contain exactly
    the expected number of contiguous base candles, and be internally
    consistent (finite OHLCV, high >= max(open, close), low <= min(open, close),
    volume >= 0). Partial, gapped, malformed or missing bars are rejected; the
    latest expected bar for every requested timeframe must be complete.
  * ``asof`` before the last expected bar close is stale/incomplete and is
    rejected. Timezone-aware timestamps are converted to UTC; naive timestamps
    are interpreted as UTC, matching CCXT candle opens in this repository.

``compute_htf_context`` reports problems in ``HTFContext.valid/reasons`` instead
of raising; ``require_htf_context`` raises ``HTFContextError`` when invalid.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Integral
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

HTF_TIMEFRAMES = ("1h", "4h", "1d")
_HTF_DELTA = {
    "1h": pd.Timedelta("1h"),
    "4h": pd.Timedelta("4h"),
    "1d": pd.Timedelta("1D"),
}
DEFAULT_MIN_BARS = {"1h": 24, "4h": 12, "1d": 3}
_OHLCV = ("open", "high", "low", "close", "volume")
_EPOCH = pd.Timestamp("1970-01-01")


class HTFContextError(ValueError):
    """Raised when a strict higher-timeframe context is required but invalid."""

    def __init__(self, context: "HTFContext"):
        self.context = context
        super().__init__(f"invalid HTF context: {context.reason or 'unknown reason'}")


@dataclass(frozen=True)
class HTFContext:
    asof: pd.Timestamp
    frames: Mapping[str, pd.DataFrame]
    valid: bool
    reasons: tuple[str, ...]
    last_closed: Mapping[str, pd.Timestamp | None] = field(default_factory=dict)

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons)

    def require_valid(self) -> "HTFContext":
        if not self.valid:
            raise HTFContextError(self)
        return self

    def snapshot(self) -> dict:
        """Small JSON-friendly summary of the newest completed bar per timeframe."""
        out = {"asof": self.asof.isoformat(), "valid": self.valid, "reason": self.reason,
               "timeframes": {}}
        for tf, frame in self.frames.items():
            if frame is None or frame.empty:
                continue
            row = frame.iloc[-1]
            prev = frame.iloc[-2] if len(frame) > 1 else None
            delta = _HTF_DELTA[tf]
            close = float(row["close"])
            change = None
            if prev is not None and float(prev["close"]) != 0.0:
                change = (close / float(prev["close"]) - 1.0) * 100.0
            out["timeframes"][tf] = {
                "bar_open": pd.Timestamp(frame.index[-1]).isoformat(),
                "bar_close": (pd.Timestamp(frame.index[-1]) + delta).isoformat(),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": close,
                "volume": float(row["volume"]),
                "change_pct": change,
            }
        return out


def _normalize_ts(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise HTFContextError(HTFContext(
            asof=pd.Timestamp(0), frames={}, valid=False,
            reasons=("invalid_asof",), last_closed={}))
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.as_unit("ns")


def _requested_min_bars(required: Sequence[str], min_bars) -> dict[str, int]:
    out = {}
    for tf in required:
        if tf not in _HTF_DELTA:
            raise ValueError(f"unsupported HTF timeframe {tf!r}; use one of {HTF_TIMEFRAMES}")
        if isinstance(min_bars, Mapping):
            value = min_bars.get(tf, DEFAULT_MIN_BARS[tf])
        elif min_bars is None:
            value = DEFAULT_MIN_BARS[tf]
        else:
            value = min_bars
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError("min_bars must be a positive integer")
        out[tf] = int(value)
    return out


def compute_htf_context(df5: pd.DataFrame, asof, *, required: Sequence[str] = HTF_TIMEFRAMES,
                        base_step: str | pd.Timedelta = "5min", min_bars=None) -> HTFContext:
    """Build completed 1h/4h/1D bars ending by ``asof`` and validate strictly."""
    asof_ts = _normalize_ts(asof)
    required = tuple(required)
    if not required:
        raise ValueError("at least one timeframe is required")
    min_map = _requested_min_bars(required, min_bars)
    base = pd.Timedelta(base_step)
    if not isinstance(base, pd.Timedelta) or base <= pd.Timedelta(0):
        raise ValueError("base_step must be a positive duration")

    reasons: list[str] = []
    empty = HTFContext(asof=asof_ts, frames={}, valid=False, reasons=(), last_closed={})

    if not isinstance(df5, pd.DataFrame) or df5.empty:
        return HTFContext(**{**empty.__dict__, "reasons": ("empty_or_missing_data",)})
    if not isinstance(df5.index, pd.DatetimeIndex):
        return HTFContext(**{**empty.__dict__, "reasons": ("index_is_not_datetime",)})
    missing_cols = [c for c in _OHLCV if c not in df5.columns]
    if missing_cols:
        return HTFContext(**{**empty.__dict__, "reasons": (
            f"missing_columns:{','.join(missing_cols)}",)})

    idx = pd.DatetimeIndex(df5.index)
    # NaT cannot be placed on either side of the cutoff and must fail closed.
    if idx.isna().any():
        reasons.append("nan_timestamps")
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    idx = idx.as_unit("ns")
    # Validate only completed candles observable at this decision time.
    # Future or forming rows must not change historical validity or values.
    observable = idx <= asof_ts - base
    df5 = df5.iloc[observable]
    idx = idx[observable]
    if getattr(idx, "is_monotonic_increasing", False) is False:
        reasons.append("unsorted_timestamps")
    if idx.duplicated().any():
        reasons.append("duplicate_timestamps")
    frame = df5[list(_OHLCV)].apply(pd.to_numeric, errors="coerce").copy()
    frame.index = idx
    if not frame.index.is_monotonic_increasing:
        frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    if frame.empty:
        return HTFContext(**{**empty.__dict__, "reasons": tuple(reasons + ["empty_after_dedup"])})

    # Every base timestamp must sit on the epoch grid for its interval.
    offsets = frame.index.asi8 - _EPOCH.value
    if bool((offsets % base.value != 0).any()):
        reasons.append("misaligned_base_timestamps")

    if frame.empty:
        return HTFContext(**{**empty.__dict__, "reasons": tuple(reasons + ["no_completed_base_bars"])})

    frames: dict[str, pd.DataFrame] = {}
    last_closed: dict[str, pd.Timestamp | None] = {}
    for tf in required:
        delta = _HTF_DELTA[tf]
        tf_ns = delta.value
        factor = int(delta // base) if delta.value % base.value == 0 else 0
        if factor <= 0:
            reasons.append(f"base_step_not_aligned:{tf}")
            frames[tf] = pd.DataFrame(columns=list(_OHLCV))
            last_closed[tf] = None
            continue
        asof_ns = asof_ts.value
        latest_open_ns = (asof_ns // tf_ns) * tf_ns - tf_ns
        need = min_map[tf]
        expected_opens = [pd.Timestamp(latest_open_ns - j * tf_ns).as_unit("ns")
                          for j in range(need - 1, -1, -1)]
        rows: list[tuple[pd.Timestamp, list[float]]] = []
        last_expected_complete = False
        for pos, bar_open in enumerate(expected_opens):
            bar_close = bar_open + delta
            is_last = pos == len(expected_opens) - 1
            bar = frame.loc[(frame.index >= bar_open) & (frame.index < bar_close)]
            if bar.empty:
                reasons.append(f"missing_bar:{tf}:{bar_open.isoformat()}")
                if is_last:
                    reasons.append(f"stale_or_incomplete_latest:{tf}:{bar_open.isoformat()}")
                continue
            expected_index = pd.date_range(bar_open, periods=factor, freq=base).as_unit("ns")
            if (len(bar) != factor or bar.index[0] != bar_open or
                    bar.index[-1] != expected_index[-1] or
                    not bar.index.equals(expected_index)):
                reasons.append(f"incomplete_bar:{tf}:{bar_open.isoformat()}")
                if is_last:
                    reasons.append(f"stale_or_incomplete_latest:{tf}:{bar_open.isoformat()}")
                continue
            values = bar.to_numpy(dtype=float)
            o, h, l, c, v = (values[:, k] for k in range(5))
            if (not np.isfinite(values).all() or
                    (v < 0).any() or (h < l).any() or
                    (h < np.maximum(o, c)).any() or (l > np.minimum(o, c)).any() or
                    (o <= 0).any() or (h <= 0).any() or (l <= 0).any() or (c <= 0).any()):
                reasons.append(f"invalid_bar:{tf}:{bar_open.isoformat()}")
                if is_last:
                    reasons.append(f"stale_or_incomplete_latest:{tf}:{bar_open.isoformat()}")
                continue
            rows.append((bar_open, [float(o[0]), float(h.max()), float(l.min()),
                                    float(c[-1]), float(v.sum())]))
            if is_last:
                last_expected_complete = True
        if rows:
            out = pd.DataFrame([r[1] for r in rows], index=pd.DatetimeIndex([r[0] for r in rows]),
                               columns=list(_OHLCV))
            frames[tf] = out
            last_closed[tf] = (rows[-1][0] + delta) if last_expected_complete else None
        else:
            frames[tf] = pd.DataFrame(columns=list(_OHLCV))
            last_closed[tf] = None
        if not last_expected_complete and not any(
                r.startswith(f"stale_or_incomplete_latest:{tf}:") for r in reasons):
            reasons.append(f"stale_or_incomplete_latest:{tf}")

    # Deduplicate reasons while keeping deterministic order.
    unique = tuple(dict.fromkeys(reasons))
    return HTFContext(asof=asof_ts, frames=frames, valid=not unique, reasons=unique,
                      last_closed=last_closed)


def require_htf_context(df5: pd.DataFrame, asof, **kwargs) -> HTFContext:
    """Same as ``compute_htf_context`` but raises ``HTFContextError`` if invalid."""
    return compute_htf_context(df5, asof, **kwargs).require_valid()
