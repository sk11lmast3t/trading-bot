"""Pytest coverage for the strict higher-timeframe context bridge."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.htf_context import (
    DEFAULT_MIN_BARS, HTFContextError, compute_htf_context, require_htf_context,
)


def _base_frame(n=6000, start="2026-01-01", price=100.0):
    """Contiguous synthetic 5m bars with deterministic but varying prices."""
    idx = pd.date_range(start, periods=n, freq="5min")
    t = np.arange(n, dtype=float)
    close = price + np.sin(t / 48.0) + t * 0.0005
    open_ = np.r_[price, close[:-1]]
    high = np.maximum(open_, close) + 0.2
    low = np.minimum(open_, close) - 0.2
    volume = 10.0 + (t % 7)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": volume}, index=idx)


def test_valid_context_aligned_to_latest_completed_bars():
    df = _base_frame()
    asof = df.index[-1] + pd.Timedelta("5min")       # exactly bar close
    ctx = compute_htf_context(df, asof)
    assert ctx.valid, ctx.reasons
    assert not ctx.reasons
    assert set(ctx.frames) == {"1h", "4h", "1d"}
    for tf in ("1h", "4h", "1d"):
        frame = ctx.frames[tf]
        assert len(frame) == DEFAULT_MIN_BARS[tf]
        assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
        assert ctx.last_closed[tf] == frame.index[-1] + pd.Timedelta({"1h": "1h", "4h": "4h", "1d": "1D"}[tf])
    # last completed 1h bar opens at 23:00 and closes at 00:00 when asof is 00:00
    assert ctx.frames["1h"].index[-1] == pd.Timestamp("2026-01-01 23:00") or \
        ctx.frames["1h"].index[-1] + pd.Timedelta("1h") == asof
    require_htf_context(df, asof)                    # does not raise


def test_future_and_forming_bars_never_change_context():
    df = _base_frame()
    asof = df.index[-1] + pd.Timedelta("5min")
    a = compute_htf_context(df, asof)
    assert a.valid
    # Poison every row at or after asof: the past context must not move.
    noisy = df.copy()
    noisy.loc[noisy.index >= asof, ["open", "high", "low", "close", "volume"]] = 1e9
    b = compute_htf_context(noisy, asof)
    assert b.valid and a.snapshot() == b.snapshot()
    # Forming 5m bar (open == asof) must not be used either.
    partial = df.copy()
    partial.loc[asof] = [1.0, 2.0, 0.5, 1.5, 999.0]
    c = compute_htf_context(partial, asof)
    assert c.valid and c.snapshot() == a.snapshot()


def test_stale_context_is_rejected():
    df = _base_frame()
    asof = df.index[-1] + pd.Timedelta("5min")
    stale = asof + pd.Timedelta("4h")
    ctx = compute_htf_context(df, stale)
    assert not ctx.valid
    assert "stale_or_incomplete_latest:1h" in ctx.reason
    with pytest.raises(HTFContextError):
        require_htf_context(df, stale)


def test_incomplete_latest_bar_is_rejected():
    df = _base_frame()
    asof = df.index[-1] + pd.Timedelta("5min")       # just closed an hour
    required = ("1h",)
    good = compute_htf_context(df, asof, required=required, min_bars=2)
    assert good.valid
    # Drop one 5m candle from the newest completed 1h bar.
    cut = df.drop(df.index[-3])
    bad = compute_htf_context(cut, asof, required=required, min_bars=2)
    assert not bad.valid and "incomplete_bar:1h" in bad.reason
    assert "stale_or_incomplete_latest:1h" in bad.reason
    with pytest.raises(HTFContextError):
        require_htf_context(cut, asof, required=required, min_bars=2)


def test_gap_inside_context_window_is_rejected():
    df = _base_frame()
    asof = df.index[-1] + pd.Timedelta("5min")
    # Remove one whole UTC-aligned 1h bar inside the 24-bar lookback.
    drop_open = df.index.max().floor("1h") - pd.Timedelta("3h")
    drop = df[(df.index >= drop_open) & (df.index < drop_open + pd.Timedelta("1h"))]
    cut = df.drop(drop.index)
    ctx = compute_htf_context(cut, asof, required=("1h",), min_bars=24)
    assert not ctx.valid and "missing_bar:1h" in ctx.reason


def test_misaligned_and_malformed_inputs_are_rejected():
    df = _base_frame(200)
    asof = df.index[-1] + pd.Timedelta("5min")
    shifted = df.copy()
    shifted.index = shifted.index + pd.Timedelta("1min")
    assert "misaligned_base_timestamps" in compute_htf_context(
        shifted, asof, required=("1h",), min_bars=1).reasons
    dup = pd.concat([df, df.iloc[[-1]]])
    assert "duplicate_timestamps" in compute_htf_context(
        dup, asof, required=("1h",), min_bars=1).reasons
    bad = df.copy()
    # Mutate a bar inside the newest completed 1h bar (asof=16:40 -> 15:00-16:00).
    bad.loc[bad.index[-9], "high"] = 0.001    # below low/open/close
    ctx = compute_htf_context(bad, asof, required=("1h",), min_bars=1)
    assert not ctx.valid and "invalid_bar:1h" in ctx.reason
    assert compute_htf_context(pd.DataFrame(), asof).reason == "empty_or_missing_data"


def test_short_window_and_custom_base_step():
    # Hourly base bars make a small 2-bar 4h context easy to build in a test.
    idx = pd.date_range("2026-01-01", periods=20, freq="1h")
    df = pd.DataFrame({"open": 1.0, "high": 1.1, "low": 0.9, "close": 1.05,
                       "volume": 2.0}, index=idx)
    asof = idx[-1] + pd.Timedelta("1h")
    ctx = compute_htf_context(df, asof, required=("4h",), base_step="1h", min_bars=2)
    assert ctx.valid, ctx.reasons
    assert len(ctx.frames["4h"]) == 2
    assert ctx.frames["4h"]["volume"].iloc[-1] == pytest.approx(8.0)
    snap = ctx.snapshot()
    assert snap["valid"] and snap["timeframes"]["4h"]["close"] == pytest.approx(1.05)
