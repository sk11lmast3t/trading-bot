import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import fetch_trend_sr_history as F  # noqa: E402
import replay_paper_exits as R  # noqa: E402
from core.trend_sr_prob import LogisticModel  # noqa: E402
from core.trend_sr_whale_proxy import VolumeShockWhaleFlow  # noqa: E402


def synth(seed, n=288 * 150, start="2026-01-01"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="5min")
    drift = np.repeat(rng.normal(0, 0.0004, n // 400 + 1), 400)[:n]
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.0025, n) + drift))
    o = np.r_[100, c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.0012, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.0012, n)))
    v = rng.lognormal(5, 0.5, n) * (1 + (rng.random(n) < 0.01) * 8)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=idx)


# ------------------------------------------------------------------ whale proxy
def test_whale_proxy_is_lookahead_safe_and_signed():
    df = synth(3, n=288 * 20)
    base = VolumeShockWhaleFlow({"X": df})
    t = pd.Timestamp("2026-01-15 12:00")
    ref = base.signal("X", t)
    # destroy everything that opens at or after t: the score at t must not change
    cut = df[df.index < t].copy()
    mutated = pd.concat([cut, df[df.index >= t] * 0.0 + 1.0])
    assert VolumeShockWhaleFlow({"X": cut}).signal("X", t) == ref
    assert VolumeShockWhaleFlow({"X": mutated}).signal("X", t) == ref


def test_whale_proxy_direction_and_scale():
    df = synth(4, n=288 * 12)
    hour = pd.Timestamp("2026-01-10 06:00")
    for up in (True, False):
        d = df.copy()
        m = (d.index >= hour) & (d.index < hour + pd.Timedelta("1h"))
        d.loc[m, "volume"] = d["volume"].max() * 50
        d.loc[m, "open"] = 100.0
        d.loc[m, "close"] = 101.0 if up else 99.0
        s = VolumeShockWhaleFlow({"X": d}).signal("X", hour + pd.Timedelta("1h"))
        assert s == (1.0 if up else -1.0)
    assert VolumeShockWhaleFlow({"X": df}).signal("Y", hour) is None
    assert VolumeShockWhaleFlow({"X": df}).signal("X", df.index[10]) is None   # no baseline yet


def test_a_constant_zero_whale_column_gets_exactly_zero_weight():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    X[:, -1] = 0.0
    y = (X[:, 0] + rng.normal(size=400) > 0).astype(float)
    m = LogisticModel().fit(X, y, min_samples=50)
    assert m.fitted and m.w[-1] == 0.0


# ------------------------------------------------------------------ fetch script
class FakeExchange:
    def __init__(self, bars):
        self.bars, self.calls = bars, 0

    def fetch_ohlcv(self, symbol, tf, since=None, limit=200):
        self.calls += 1
        return [b for b in self.bars if b[0] >= since][:limit]


def test_fetch_paginates_dedupes_and_resumes(tmp_path):
    t0 = int(pd.Timestamp("2026-01-01").timestamp() * 1000)
    bars = [[t0 + i * F.BAR_MS, 1, 2, 0.5, 1.5, 10] for i in range(450)]
    ex = FakeExchange(bars)
    args = ["--out", str(tmp_path), "--symbols", "PEPE/USDT:USDT", "--since", "2026-01-01",
            "--until", "2026-01-03"]
    F.main(args, exchange=ex)
    path = tmp_path / "PEPE_USDT_5m.csv"
    df = pd.read_csv(path, parse_dates=["timestamp"])
    assert len(df) == 450 and df["timestamp"].is_unique and ex.calls >= 3
    F.main(args, exchange=ex)                         # resume: nothing new, file unchanged
    assert len(pd.read_csv(path)) == 450


def test_fetch_refuses_live_and_research_folders():
    for name in ("logs", "data_kucoin", os.path.join("data", "paper_sessions"), "models"):
        with pytest.raises(SystemExit):
            F.ensure_isolated(os.path.join(F.REPO, name, "x"))
    assert F.ensure_isolated("/tmp/replay_data_ok")


# ------------------------------------------------------------------ exit replay on hand-made bars
def args_ns(**kw):
    d = dict(capital=50.0, maker=0.0002, taker=0.0005, slippage=0.0003, hold_minutes=525600.0,
             early_exit_r=1.0, stagnation_hours=6.0, stagnation_band_r=0.25)
    d.update(kw)
    return type("A", (), d)()


def flat_frame(n, price=100.0):
    idx = pd.date_range("2026-03-01 00:00", periods=n, freq="5min")
    return pd.DataFrame({"open": price, "high": price * 1.0005, "low": price * 0.9995,
                         "close": price, "volume": 1.0}, index=idx)


T0 = pd.Timestamp("2026-03-01 01:00")


def run(df, **kw):
    rep = R.ExitReplayer(R.build_config(args_ns(**kw)))
    return rep.run_unit_trade("X/USDT", df, 1, 100.0, 98.0, 105.0, T0)


def test_stop_loss_is_about_minus_one_r_after_costs():
    df = flat_frame(60)
    hit = df.index == T0 + pd.Timedelta("20min")
    df.loc[hit, ["open", "high", "low", "close"]] = [100.0, 100.1, 97.9, 98.5]
    out = run(df)
    assert out["reason"] == "STOP LOSS" and -1.1 < out["r"] < -0.9      # planned R includes costs


def test_gap_through_the_stop_fills_at_the_open_so_the_loss_exceeds_one_r():
    df = flat_frame(60)
    df.loc[df.index >= T0 + pd.Timedelta("20min"), ["open", "high", "low", "close"]] = 97.0
    out = run(df)
    assert out["reason"] == "STOP LOSS" and out["r"] < -1.3


def test_early_exit_fires_once_net_reaches_one_r():
    df = flat_frame(60)
    later = df.index >= T0 + pd.Timedelta("15min")
    df.loc[later, ["open", "high", "low", "close"]] = [102.5, 102.6, 102.4, 102.5]
    out = run(df)
    assert out["reason"] == "EARLY PROFIT EXIT" and out["r"] >= 0.99


def test_early_exit_off_keeps_the_trade_open_to_the_data_end():
    df = flat_frame(60)
    later = df.index >= T0 + pd.Timedelta("15min")
    df.loc[later, ["open", "high", "low", "close"]] = [102.5, 102.6, 102.4, 102.5]
    out = run(df, early_exit_r=0.0, stagnation_hours=0.0)
    assert out["status"] == "open_at_end"


def test_stagnation_exit_after_six_hours_inside_the_band():
    df = flat_frame(12 * 12)                              # 12h of flat bars from 00:00
    out = run(df)
    assert out["reason"] == "STAGNATION EXIT"
    assert 360 <= out["hold_min"] <= 370 and abs(out["r"]) <= 0.4


def test_take_profit_when_early_exit_is_disabled():
    df = flat_frame(60)
    later = df.index >= T0 + pd.Timedelta("15min")
    df.loc[later, ["open", "high", "low", "close"]] = [105.5, 106.0, 105.4, 105.8]
    out = run(df, early_exit_r=0.0)
    assert out["reason"] == "TAKE PROFIT" and out["r"] > 1.5


def test_hold_cap_closes_a_trade_that_nothing_else_closes():
    df = flat_frame(12 * 12)
    out = run(df, early_exit_r=0.0, stagnation_hours=0.0, hold_minutes=120.0)
    assert out["reason"] == "Time exit (wall-clock)" and 115 <= out["hold_min"] <= 125


# ------------------------------------------------------------------ portfolio rules
def fake_sample(sym, t, side=1, entry=100.0, stop=98.0, target=105.0):
    return {"symbol": sym, "decision_time": pd.Timestamp(t), "side": side, "entry_ref_1h": entry,
            "entry_open": entry, "stop": stop, "target": target}


FRAMES = {k: flat_frame(12 * 24 * 4) for k in ("A/USDT", "B/USDT", "C/USDT", "D/USDT")}


def stub_replayer(results):
    class S:
        def run_unit_trade(self, sym, df, side, entry, stop, target, t0):
            return results[(sym, t0)]
    return S()


def closed(exit_time, pnl_unit, r):
    return {"status": "closed", "exit_time": pd.Timestamp(exit_time), "reason": "STOP LOSS",
            "exit_price": 98.0, "pnl_unit": pnl_unit, "r": r, "fees_unit": 0.1, "slippage_unit": 0.05,
            "hold_min": 60.0}


def test_portfolio_caps_and_symbol_rule():
    from core.trend_sr_prob import Params
    cfg = R.build_config(args_ns())
    t = pd.Timestamp("2026-03-02 00:00")
    samples = [fake_sample(s, t) for s in ("A/USDT", "B/USDT", "C/USDT", "D/USDT")]
    samples.append(fake_sample("A/USDT", t + pd.Timedelta("1h")))
    res = {(s["symbol"], s["decision_time"]): closed(t + pd.Timedelta("24h"), 0.1, 0.5) for s in samples}
    trades, skips = R.portfolio_replay(samples, lambda s, i: True, lambda s, i: 0.7, FRAMES, cfg,
                                       stub_replayer(res), {}, 50.0, Params(), "t")
    assert len(trades) <= 3
    assert skips.get("max_open", 0) + skips.get("margin_allocation_cap", 0) + skips.get("gross_exposure_cap", 0) >= 1
    assert skips.get("symbol_already_open") == 1                 # second A while the first is open
    assert sum(tr["symbol"] == "A/USDT" for tr in trades) == 1


def test_drawdown_halt_blocks_new_entries_for_good():
    from core.trend_sr_prob import Params
    cfg = R.build_config(args_ns())
    t0 = pd.Timestamp("2026-03-02 00:00")
    first = fake_sample("A/USDT", t0)
    later = fake_sample("B/USDT", t0 + pd.Timedelta("48h"))
    res = {("A/USDT", t0): closed(t0 + pd.Timedelta("1h"), -50.0, -1.0)}     # huge loss
    res[("B/USDT", later["decision_time"])] = closed(later["decision_time"] + pd.Timedelta("1h"), 1.0, 1.0)
    trades, skips = R.portfolio_replay([first, later], lambda s, i: True, lambda s, i: 0.7, FRAMES, cfg,
                                       stub_replayer(res), {}, 50.0, Params(), "t")
    assert [tr["symbol"] for tr in trades] == ["A/USDT"] and skips.get("drawdown_halt") == 1


def test_summary_outlier_checks():
    trades = [{"status": "closed", "exit_time": pd.Timestamp("2026-03-0%d" % d), "pnl": p, "r": p,
               "fees": 0.1, "slippage": 0.05, "symbol": s, "exit_reason": "EARLY PROFIT EXIT",
               "hold_min": 60.0}
              for d, p, s in ((1, 5.0, "A"), (2, 4.0, "A"), (3, -1.0, "B"), (4, -1.0, "C"))]
    s = R.summarize(trades, 50.0, {}, 10, "x")
    assert s["net_pnl"] == pytest.approx(7.0) and s["pnl_without_best_symbol"] == pytest.approx(-2.0)
    assert s["pnl_without_top2_trades"] == pytest.approx(-2.0)


# ------------------------------------------------------------------ end to end on synthetic history
@pytest.fixture(scope="module")
def history(tmp_path_factory):
    from dataclasses import replace
    from core.trend_sr_prob import Params
    d = tmp_path_factory.mktemp("hist")
    for i, base in enumerate(("AAA", "BBB", "CCC")):
        df = synth(10 + i)
        df.rename_axis("timestamp").reset_index().to_csv(d / f"{base}_USDT_5m.csv", index=False)
    # These short synthetic series exercise replay mechanics. The real
    # file/partition gate is tested separately in test_phase5_consumer_gates.
    def synthetic_window(data_dir, symbols, start, end, *, search_only=False):
        frames = {}
        for symbol in symbols:
            base = R.base_of(symbol)
            frame = pd.read_csv(os.path.join(data_dir, f"{base}_USDT_5m.csv"),
                                index_col="timestamp", parse_dates=True)
            frames[f"{base}/USDT"] = frame.loc[frame.index < end]
        return frames

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(R, "load_research_window", synthetic_window)
        # Small fixture only. Production training retains its minimum of 150.
        patch.setattr(R, "Params", lambda: replace(Params(), min_train_samples=3))
        yield str(d)


def test_train_then_replay_end_to_end(history, tmp_path):
    syms = ["AAA", "BBB", "CCC"]
    model = str(tmp_path / "m_none.json")
    R.main(["train", "--data", history, "--symbols", *syms, "--train-start", "2026-02-10",
            "--train-end", "2026-04-10", "--whale", "none", "--out", model])
    with pytest.raises(SystemExit):                       # refuses to overwrite
        R.main(["train", "--data", history, "--symbols", *syms, "--train-start", "2026-02-10",
                "--train-end", "2026-04-10", "--out", model])
    out = tmp_path / "out"
    common = ["replay", "--data", history, "--symbols", *syms, "--model", model, "--out", str(out),
              "--random-runs", "3"]
    with pytest.raises(SystemExit):                       # inside training window + embargo
        R.main(common + ["--start", "2026-04-12", "--end", "2026-05-25"])
    R.main(common + ["--start", "2026-04-20", "--end", "2026-05-25", "--label", "c"])
    names = sorted(os.listdir(out))
    assert {"c_model_trades.csv", "c_model_summary.json", "c_random0_trades.csv",
            "c_random_runs.csv"} <= set(names)
    with pytest.raises(SystemExit):                       # outputs are never overwritten
        R.main(common + ["--start", "2026-04-20", "--end", "2026-05-25", "--label", "c"])


def test_replay_is_deterministic_and_whale_model_needs_whale_flag(history, tmp_path):
    syms = ["AAA", "BBB"]
    model = str(tmp_path / "m_w.json")
    R.main(["train", "--data", history, "--symbols", *syms, "--train-start", "2026-02-10",
            "--train-end", "2026-04-10", "--whale", "volume_shock", "--out", model])
    base = ["replay", "--data", history, "--symbols", *syms, "--model", model, "--start", "2026-04-20",
            "--end", "2026-05-25", "--mode", "model"]
    with pytest.raises(SystemExit):
        R.main(base + ["--out", str(tmp_path / "x"), "--whale", "none"])
    R.main(base + ["--out", str(tmp_path / "a"), "--whale", "volume_shock"])
    R.main(base + ["--out", str(tmp_path / "b"), "--whale", "volume_shock"])
    a = pd.read_csv(tmp_path / "a" / "run_model_trades.csv")
    b = pd.read_csv(tmp_path / "b" / "run_model_trades.csv")
    pd.testing.assert_frame_equal(a, b)


def test_train_refuses_the_live_model_path(history):
    with pytest.raises(SystemExit):
        R.main(["train", "--data", history, "--symbols", "AAA", "--train-start", "2026-02-10",
                "--train-end", "2026-04-10", "--out", R.DEFAULT_MODEL_PATH])
