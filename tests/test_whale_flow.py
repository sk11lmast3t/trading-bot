"""Pytest coverage for the clean whale-flow provider interface."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.whale_flow import (
    LegacyWhaleFlowProvider, NeutralWhaleProvider, StaticWhaleProvider, STATUS_AVAILABLE,
    STATUS_STALE, STATUS_UNAVAILABLE, WhaleFlowProvider, WhaleSignal,
    VolumeShockWhaleProvider, provider_coverage, volume_shock_scores,
)
from core.trend_sr_whale_proxy import VolumeShockWhaleFlow


def _synth(n=288 * 12, seed=4):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="5min")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    o = np.r_[100.0, c[:-1]]
    h = np.maximum(o, c) * 1.001
    l = np.minimum(o, c) * 0.999
    v = rng.lognormal(5, 0.4, n) * (1 + (rng.random(n) < 0.01) * 8)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=idx)


def test_neutral_provider_is_unavailable_not_zero():
    p = NeutralWhaleProvider()
    s = p.signal_detail("BTC/USDT", "2026-01-01 01:00")
    assert s.status == STATUS_UNAVAILABLE and s.value is None
    assert s.source == "neutral" and "neutral" in s.reason
    assert p.signal("BTC/USDT", "2026-01-01 01:00") is None
    assert p.available_symbols() == frozenset()


def test_static_provider_is_point_in_time_and_detects_stale():
    p = StaticWhaleProvider(
        {"BTC/USDT": {"2026-01-01 01:00": 0.4, "2026-01-01 03:00": -0.7}},
        max_age="90min",
    )
    assert p.signal_detail("BTC/USDT", "2026-01-01 00:59").status == STATUS_UNAVAILABLE
    assert p.signal_detail("BTC/USDT", "2026-01-01 01:00").value == 0.4
    carried = p.signal_detail("BTC/USDT", "2026-01-01 01:30")
    assert carried.status == STATUS_AVAILABLE and carried.value == 0.4
    assert carried.reason == "carried_forward"
    stale = p.signal_detail("BTC/USDT", "2026-01-01 02:31")
    assert stale.status == STATUS_STALE and stale.value is None
    # Future observations are never visible early.
    assert p.signal_detail("BTC/USDT", "2026-01-01 02:59").status == STATUS_STALE
    exact_future = p.signal_detail("BTC/USDT", "2026-01-01 03:00")
    assert exact_future.value == -0.7
    assert p.signal_detail("ETH/USDT", "2026-01-01 01:00").status == STATUS_UNAVAILABLE


def test_static_provider_validation():
    with pytest.raises(ValueError):
        StaticWhaleProvider({"X": {"2026-01-01": 1.5}})
    with pytest.raises(ValueError):
        StaticWhaleProvider({"X": {"2026-01-01": float("nan")}})
    with pytest.raises(ValueError):
        StaticWhaleProvider({"X": {"2026-01-01": 0.1}}, max_age="-1min")
    with pytest.raises(TypeError):
        StaticWhaleProvider({"X": [1, 2]})
    with pytest.raises(ValueError):
        WhaleSignal("X", pd.Timestamp("2026-01-01"), None, STATUS_AVAILABLE, "x")


def test_volume_shock_provider_is_lookahead_safe_and_bounded():
    df = _synth()
    p = VolumeShockWhaleProvider({"X": df})
    t = pd.Timestamp("2026-01-10 06:00")
    ref = p.signal_detail("X", t)
    assert ref.status in (STATUS_AVAILABLE, STATUS_UNAVAILABLE)
    cut = df[df.index < t].copy()
    mutated = pd.concat([cut, df[df.index >= t] * 0.0 + 1.0])
    assert p.signal("X", t) == VolumeShockWhaleProvider({"X": cut}).signal("X", t)
    assert p.signal("X", t) == VolumeShockWhaleProvider({"X": mutated}).signal("X", t)
    assert p.signal_detail("Y", t).status == STATUS_UNAVAILABLE
    scores = volume_shock_scores(df)
    assert not scores.empty
    # 48-hour warmup + one full completed hour before the first z-score exists.
    assert scores.index.min() == df.index.min().floor("1h") + pd.Timedelta(hours=49)
    assert ((scores >= -1.0) & (scores <= 1.0)).all()
    assert issubclass(VolumeShockWhaleFlow, VolumeShockWhaleProvider)


def test_volume_shock_direction_and_complete_hour_requirement():
    df = _synth(seed=5)
    hour = pd.Timestamp("2026-01-05 06:00")
    for up in (True, False):
        d = df.copy()
        mask = (d.index >= hour) & (d.index < hour + pd.Timedelta("1h"))
        d.loc[mask, "volume"] = d["volume"].max() * 50
        d.loc[mask, "open"] = 100.0
        d.loc[mask, "close"] = 101.0 if up else 99.0
        s = VolumeShockWhaleProvider({"X": d}).signal("X", hour + pd.Timedelta("1h"))
        assert s == (1.0 if up else -1.0)
    # Dropping one 5m candle makes the hour incomplete and therefore unavailable.
    cut_hour = df.drop(df[(df.index >= hour) & (df.index < hour + pd.Timedelta("1h"))].index[3])
    p = VolumeShockWhaleProvider({"X": cut_hour})
    assert p.signal("X", hour + pd.Timedelta("1h")) is None


def test_legacy_adapter_and_coverage_counts():
    class Old:
        def signal(self, symbol, ts):
            if symbol == "X":
                return 0.25
            if symbol == "BAD":
                return 2.0
            if symbol == "ERR":
                raise RuntimeError("boom")
            return None

    p = LegacyWhaleFlowProvider(Old())
    assert p.signal_detail("X", "2026-01-01").status == STATUS_AVAILABLE
    assert p.signal_detail("BAD", "2026-01-01").status == "invalid"
    assert p.signal_detail("ERR", "2026-01-01").status == "error"
    assert p.signal_detail("Y", "2026-01-01").status == STATUS_UNAVAILABLE
    cov = provider_coverage(p, ["X", "Y"], "2026-01-01", "2026-01-01 04:00", freq="1h")
    assert cov["X"]["total"] == 4 and cov["X"]["available"] == 4
    assert cov["X"]["coverage_pct"] == 100.0
    assert cov["Y"]["available"] == 0 and cov["Y"]["coverage_pct"] == 0.0
    assert isinstance(p, WhaleFlowProvider)
