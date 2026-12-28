import json

import numpy as np
import pandas as pd
import pytest

from core.strategies import Signal
from core.trend_sr_live import (
    MIN_5M_BARS, TrendSrProbStrategy, decide_from_sample, latest_setup_sample, load_model,
    save_model,
)
from core.trend_sr_prob import (
    FEATURES, Costs, LogisticModel, Params, generate_samples,
)


def _series(n=24000, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="5min")
    t = np.arange(n)
    base = 100 + 6 * np.sin(t / 900) + 3 * np.sin(t / 230)
    close = base + np.cumsum(rng.normal(0, 0.05, n)) * 0.3
    open_ = np.r_[close[0], close[:-1]]
    hi = np.maximum(open_, close) + np.abs(rng.normal(0, 0.12, n))
    lo = np.minimum(open_, close) - np.abs(rng.normal(0, 0.12, n))
    volume = rng.uniform(50, 150, n)
    volume[::7] *= 2
    return pd.DataFrame({"open": open_, "high": hi + .5, "low": lo - .5, "close": close,
                         "volume": volume}, index=idx)


@pytest.fixture(scope="module")
def data():
    df = _series()
    samples, _ = generate_samples(df, "X")
    return df, samples


def test_live_decision_matches_backtest_bar_by_bar(data):
    df, samples = data
    params, costs = Params(), Costs()
    by_time = {s["decision_time"]: s for s in samples}
    hits = [t for t in by_time if (df.index < t).sum() >= MIN_5M_BARS][:12]
    assert len(hits) >= 5, "synthetic data must produce setups, or this test proves nothing"
    for t in hits:
        got, why = latest_setup_sample(df[df.index < t], params, costs)
        assert got is not None and why == "setup"
        ref = by_time[t]
        assert got["side"] == ref["side"]
        assert np.allclose(got["features"], ref["features"], rtol=0, atol=1e-9)
        assert got["stop"] == pytest.approx(ref["stop"]) and got["target"] == pytest.approx(ref["target"])
        assert got["entry_ref_1h"] == pytest.approx(ref["entry_ref_1h"])
    # hours where the backtest found nothing must also give nothing live
    boundaries = [t for t in pd.date_range(df.index[MIN_5M_BARS], df.index[-1], freq="1h")
                  if t not in by_time and (df.index < t).sum() >= MIN_5M_BARS][::40][:25]
    assert len(boundaries) >= 10
    for t in boundaries:
        got, _ = latest_setup_sample(df[df.index < t], params, costs)
        assert got is None


def test_future_bars_do_not_change_the_decision(data):
    df, samples = data
    t = [s["decision_time"] for s in samples if (df.index < s["decision_time"]).sum() >= MIN_5M_BARS][0]
    a, _ = latest_setup_sample(df[df.index < t], Params(), Costs())
    noisy = df.copy()
    noisy.loc[noisy.index >= t, ["open", "high", "low", "close"]] *= 3.0   # the "future"
    b, _ = latest_setup_sample(noisy[noisy.index < t], Params(), Costs())
    assert np.allclose(a["features"], b["features"], atol=1e-12)


def test_live_setup_consumes_validated_context_without_future_simulation(data, monkeypatch):
    from core import trend_sr_prob

    df, samples = data
    t = next(s["decision_time"] for s in samples
             if (df.index < s["decision_time"]).sum() >= MIN_5M_BARS)
    prefix = df[df.index < t]

    def forbidden(*_args, **_kwargs):
        raise AssertionError("live setup must not independently resample or simulate future bars")

    monkeypatch.setattr(trend_sr_prob, "resample_ohlcv", forbidden)
    monkeypatch.setattr(trend_sr_prob, "sim_fixed", forbidden)
    monkeypatch.setattr(trend_sr_prob, "sim_runner", forbidden)
    sample, reason = latest_setup_sample(prefix, Params(), Costs(), asof=t)

    assert reason == "setup"
    assert sample is not None
    assert sample["htf_context_asof"] == t.isoformat()
    assert sample["entry_open"] is None
    assert sample["entry_time"] == t


def test_not_hour_boundary_and_short_history_hold(data):
    df, _ = data
    got, why = latest_setup_sample(df.iloc[:MIN_5M_BARS + 3], Params(), Costs())
    assert got is None and why == "not_hour_boundary"
    got, why = latest_setup_sample(df.iloc[:500], Params(), Costs())
    assert got is None and why == "not_enough_bars"


def test_gate_follows_portfolio_rules():
    p = Params()
    s = {"align1": 1, "net_rr": 2.0}
    assert decide_from_sample(s, 0.40, p)[2] == "p_below_min"
    assert decide_from_sample(s, 0.50, p)[0] is True
    c = {"align1": -1, "net_rr": 2.0}
    assert decide_from_sample(c, 0.60, p)[2] == "counter_trend_low_p"
    assert decide_from_sample(c, 0.70, p)[0] is True
    assert decide_from_sample({"align1": 1, "net_rr": 1.0}, 0.46, p)[2] == "ev_not_positive"


def test_model_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(FEATURES)))
    y = (X[:, 0] + rng.normal(size=400) > 0).astype(float)
    m = LogisticModel().fit(X, y)
    assert m.fitted
    path = str(tmp_path / "m.json")
    save_model(m, path, {"note": "test"})
    again = load_model(path)
    assert np.allclose(m.predict(X), again.predict(X))
    with open(path, encoding="utf-8") as stream:
        payload = json.load(stream)
    assert payload["meta"]["model_sha256"]
    payload["w"][0] += 0.01
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact hash"):
        load_model(str(tampered))
    with pytest.raises(FileExistsError):
        save_model(m, path)


def test_model_with_wrong_features_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"features": ["a"], "fitted": False, "base_rate": 0.4}))
    with pytest.raises(ValueError):
        load_model(str(path))


class _Cfg:
    mode = "paper"


def test_strategy_is_paper_only_and_fails_closed_without_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        TrendSrProbStrategy(_Cfg(), model_path=str(tmp_path / "missing.json"))
    m = LogisticModel()
    path = str(tmp_path / "m.json")
    save_model(m, path)

    class Live:
        mode = "live"
    with pytest.raises(ValueError):
        TrendSrProbStrategy(Live(), model_path=path)


def test_strategy_emits_setup_matching_the_backtest(data, tmp_path):
    df, samples = data
    path = str(tmp_path / "m.json")
    from core.trend_sr_prob import STRATEGY_FEATURE_VERSION
    rng = np.random.default_rng(2)
    x = rng.normal(size=(400, len(FEATURES)))
    model = LogisticModel().fit(x, (x[:, 0] > 0).astype(float))
    model.w[:] = 0
    model.w[0] = 5
    save_model(model, path, {"non_target_r": -1.0, "feature_version": STRATEGY_FEATURE_VERSION})
    strat = TrendSrProbStrategy(_Cfg(), model_path=path)
    t = [s["decision_time"] for s in samples if (df.index < s["decision_time"]).sum() >= MIN_5M_BARS][0]
    ref = next(s for s in samples if s["decision_time"] == t)
    strat.clock = lambda: t
    out = strat.analyze(df[df.index < t])
    assert out.signal == (Signal.LONG if ref["side"] == 1 else Signal.SHORT)
    assert out.stop_loss == pytest.approx(ref["stop"]) and out.take_profit == pytest.approx(ref["target"])
    assert out.strategy_name == "trend_sr_prob"
