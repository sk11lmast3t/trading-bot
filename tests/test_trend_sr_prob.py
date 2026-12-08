"""Tests for the isolated research module core/trend_sr_prob.py."""
import numpy as np
import pandas as pd
import pytest

from core.trend_sr_prob import (
    Costs, LogisticModel, Params, expected_value, generate_samples,
    resample_ohlcv, run_portfolio, size_position, trend_memory,
)


def _synthetic_5m(days=60, seed=7):
    rng = np.random.default_rng(seed)
    n = days * 288
    idx = pd.date_range("2026-01-01", periods=n, freq="5min")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.0015, n)) + 0.3 * np.sin(np.arange(n) / 900))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, 0.001, n)) * close
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + spread,
                         "low": np.minimum(open_, close) - spread,
                         "volume": rng.uniform(50, 150, n), "close": close}, index=idx)


def test_expected_value_formula():
    assert expected_value(0.5, 2.0) == pytest.approx(0.5)
    assert expected_value(0.3, 2.0) == pytest.approx(-0.1)


def test_resample_drops_incomplete_bar():
    df = _synthetic_5m(days=2).iloc[:-3]
    out = resample_ohlcv(df, "1h")
    assert out.index[-1] + pd.Timedelta("1h") <= df.index[-1] + pd.Timedelta("5min")


def test_trend_memory_is_causal():
    bars = resample_ohlcv(_synthetic_5m(), "1h")
    full = trend_memory(bars)
    cut = trend_memory(bars.iloc[:600])
    pd.testing.assert_frame_equal(full.iloc[:600], cut)


def test_size_position_hard_caps_and_scaling():
    prm = Params()
    for p in (0.5, 0.75, 0.99):
        for stop in (0.001, 0.006, 0.04):
            notional, risk = size_position(100.0, p, 1.0, stop, 0.0026, prm)
            assert risk <= prm.max_risk + 1e-12
            assert notional <= 100.0 * prm.notional_cap + 1e-9
    lo = size_position(100.0, 0.5, 0.5, 0.02, 0.0026, prm)[1]
    hi = size_position(100.0, 0.8, 0.5, 0.02, 0.0026, prm)[1]
    assert hi > lo
    assert size_position(100.0, 0.3, 0.5, 0.02, 0.0026, prm) == (0.0, 0.0)
    assert size_position(100.0, 0.9, -0.1, 0.02, 0.0026, prm) == (0.0, 0.0)


def test_logistic_fallback_and_fit():
    m = LogisticModel().fit(np.zeros((10, 3)), np.array([1, 0] * 5), min_samples=150)
    assert not m.fitted and m.predict(np.zeros((2, 3))) == pytest.approx([0.5, 0.5])
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 2)); y = (X[:, 0] + rng.normal(0, 0.5, 600) > 0).astype(float)
    m = LogisticModel().fit(X, y)
    assert m.fitted and m.predict([[2.0, 0.0]])[0] > m.predict([[-2.0, 0.0]])[0]


def test_samples_do_not_depend_on_future_data():
    df = _synthetic_5m(days=60)
    cut = df.index[0] + pd.Timedelta(days=40)
    full, _ = generate_samples(df, "X", warmup_bars=0)
    part, _ = generate_samples(df[df.index < cut], "X", warmup_bars=0)
    key = lambda s: (s["decision_time"], s["side"])
    # compare setups whose outcome resolved before the cut (their inputs cannot
    # have used later data); features and levels must be identical
    full_d = {key(s): s for s in full if s["exit_time_fixed"] < cut - pd.Timedelta(days=2)}
    assert full_d
    part_d = {key(s): s for s in part}
    for k, s in full_d.items():
        assert k in part_d
        assert np.allclose(s["features"], part_d[k]["features"])


def test_portfolio_never_exceeds_caps():
    df = _synthetic_5m(days=90, seed=3)
    samples, counts = generate_samples(df, "X", warmup_bars=0)
    prm = Params()
    for s in samples:
        s["p"] = 0.95; s["ev"] = 5.0   # extreme confidence must still be capped
    for variant in ("fixed", "hybrid"):
        res = run_portfolio(samples, variant, prm, Costs())
        for t in res["trades"]:
            assert t["risk_frac"] <= prm.max_risk + 1e-12
            assert t["notional"] <= prm.notional_cap * max(100.0, res["end_equity"], max(e for _, e in res["curve"])) + 1e-9
        assert res["end_equity"] > 0
