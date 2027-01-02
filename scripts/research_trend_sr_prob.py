"""Read-only research backtest for core/trend_sr_prob.py (SEARCH partition only).

Walk-forward: for each test month the probability model is fitted only on
setups whose outcome was fully resolved before that month began. Months before
the first test month only produce training data. The validation and holdout
partitions are never loaded, and the script never writes anywhere except an
optional --out text file (it refuses to overwrite).

    python scripts/research_trend_sr_prob.py --data data_kucoin
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.trend_sr_prob import (  # noqa: E402
    FEATURES, Costs, LogisticModel, Params, expected_value, generate_samples, run_portfolio,
    non_target_expectation,
)
from core.research_data import complete_samples, select_splits, validated_splits  # noqa: E402
from evolve.splits import load_partition  # noqa: E402


def _stats(returns):
    r = np.asarray(returns, float)
    if len(r) == 0:
        return "n=0"
    se = r.std(ddof=1) / math.sqrt(len(r)) if len(r) > 1 else float("nan")
    t = r.mean() / se if se and se > 0 else float("nan")
    return (f"n={len(r)} mean={r.mean() * 1e4:+.1f}bps median={np.median(r) * 1e4:+.1f}bps "
            f"win={100 * (r > 0).mean():.1f}% t={t:+.2f}")


def _wilson_interval(successes, trials, z=1.959963984540054):
    """95% Wilson interval for an observed binary event rate.

    This quantifies finite-sample uncertainty in a reliability bucket. It is
    descriptive only: it does not turn an uncalibrated forecast into a
    calibrated probability or account for dependence between trades.
    """
    if (isinstance(successes, bool) or isinstance(trials, bool) or
            not isinstance(successes, (int, np.integer)) or
            not isinstance(trials, (int, np.integer)) or
            trials <= 0 or successes < 0 or successes > trials or
            not math.isfinite(float(z)) or z <= 0):
        raise ValueError("Wilson interval requires 0 <= successes <= positive trials and z > 0")
    rate = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (rate + z2 / (2.0 * trials)) / denom
    radius = z * math.sqrt(rate * (1.0 - rate) / trials + z2 / (4.0 * trials * trials)) / denom
    return max(0.0, center - radius), min(1.0, center + radius)


def _portfolio_block(name, result, start_equity, params):
    trades = result["trades"]
    lines = [f"  [{name}]"]
    if not trades:
        lines.append("    no trades taken")
        return lines
    key = "ret_hybrid" if name == "hybrid" else "ret_fixed"
    pnl = np.array([t["pnl"] for t in trades])
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    curve = np.array([e for _, e in result["curve"]], float)
    dd = float(((np.maximum.accumulate(curve) - curve) / np.maximum.accumulate(curve)).max()) if len(curve) else 0.0
    lines += [
        f"    trades={len(trades)} wins={len(wins)} losses={len(losses)} win rate={100 * len(wins) / len(trades):.1f}%",
        f"    avg win=${wins.mean() if len(wins) else 0:.3f} avg loss=${losses.mean() if len(losses) else 0:.3f}",
        f"    net PnL=${pnl.sum():+.2f} on ${start_equity:.0f} ({100 * pnl.sum() / start_equity:+.2f}%), "
        f"end equity=${result['end_equity']:.2f}, max drawdown (closed trades)={100 * dd:.2f}%",
        f"    per-trade net return on notional: {_stats([t[key] for t in trades])}",
        f"    skipped by portfolio rules: {result['skips']}",
        f"    halted by drawdown breaker: {result['halted']}",
    ]
    risk = np.array([t["risk_frac"] for t in trades])
    p = np.array([t["p"] for t in trades])
    notional = np.array([t["notional"] for t in trades])
    lines.append(f"    risk fraction per trade: min={risk.min():.4f} max={risk.max():.4f} "
                 f"(hard cap {params.max_risk}); notional max=${notional.max():.1f}; "
                 f"corr(p, risk)={np.corrcoef(p, risk)[0, 1]:+.2f}" if len(set(p)) > 1 else
                 f"    risk fraction per trade: min={risk.min():.4f} max={risk.max():.4f}")
    for side, label in ((1, "long"), (-1, "short")):
        sub = [t for t in trades if t["side"] == side]
        if sub:
            lines.append(f"    {label}: {len(sub)} trades, net ${sum(t['pnl'] for t in sub):+.2f}")
    for al, label in ((1, "trend-aligned"), (0, "range"), (-1, "counter-trend")):
        sub = [t for t in trades if t["align1"] == al]
        if sub:
            lines.append(f"    {label}: {len(sub)} trades, net ${sum(t['pnl'] for t in sub):+.2f}")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data_kucoin")
    ap.add_argument("--symbols", nargs="*", help="subset, e.g. BTC/USDT ETH/USDT")
    ap.add_argument("--first-test-month", type=int, default=4,
                    help="0-based index into the 10 search months (default 4 = month 5)")
    ap.add_argument("--out", help="write the report here (refuses to overwrite)")
    args = ap.parse_args(argv)
    if args.out and os.path.exists(args.out):
        raise SystemExit(f"Refusing to overwrite existing file: {args.out}")

    params, costs = Params(), Costs()
    splits = validated_splits(args.data, aligned=True)
    splits = select_splits(splits, args.symbols)
    if not splits:
        raise SystemExit("no symbols selected")
    months = next(iter(splits.values())).search
    t0 = time.time()
    all_samples, counts_total, mark_frames = [], {}, {}
    for sym, split in sorted(splits.items()):
        df = load_partition(split, "search", warmup_bars=6000)
        mark_frames[sym] = df[["close"]]
        samples, counts = generate_samples(df, sym, params, costs,
                                           start=months[0][0], end=months[-1][1])
        samples = complete_samples(samples, months[-1][1], params)
        all_samples += samples
        for k, v in counts.items():
            counts_total[k] = counts_total.get(k, 0) + v
        print(f"  {sym}: {len(samples)} setups ({time.time() - t0:.0f}s)", file=sys.stderr)

    X_all = np.array([s["features"] for s in all_samples], float) if all_samples else np.zeros((0, len(FEATURES)))
    test_samples, fit_info = [], []
    for m in range(args.first_test_month, len(months)):
        m_start, m_end = pd.Timestamp(months[m][0]), pd.Timestamp(months[m][1])
        tr = [i for i, s in enumerate(all_samples)
              if s["decision_time"] < m_start and s["exit_time_fixed"] < m_start]
        te = [i for i, s in enumerate(all_samples) if m_start <= s["decision_time"] < m_end]
        if not te:
            continue
        y = np.array([all_samples[i]["label"] for i in tr], float)
        model = LogisticModel().fit(X_all[tr], y, min_samples=params.min_train_samples)
        non_target_r = non_target_expectation([all_samples[i] for i in tr])
        if not model.fitted or non_target_r is None:
            fit_info.append((m_start.strftime("%Y-%m"), len(tr), False, model.base_rate, 0))
            continue
        pred = model.predict(X_all[te])
        for i, p in zip(te, pred):
            s = dict(all_samples[i])
            s["p"] = float(p)
            s["ev"] = expected_value(float(p), s["net_rr"], non_target_r)
            s["base_rate"] = model.base_rate
            test_samples.append(s)
        fit_info.append((m_start.strftime("%Y-%m"), len(tr), model.fitted, model.base_rate, len(te)))

    out = []
    w = out.append
    w("TREND/S-R/PROBABILITY RESEARCH BACKTEST (search partition only; validation and holdout not loaded)")
    w(f"Symbols: {', '.join(sorted(splits))}")
    w(f"Search months: {months[0][0]:%Y-%m} .. {months[-1][0]:%Y-%m}; test months start at index {args.first_test_month}")
    w(f"Costs: fee {costs.fee} per side, slippage {costs.slippage} (round trip {costs.round_trip * 100:.2f}%), spot-style, 1x")
    w("Parameters were fixed in advance and NOT tuned on these results.")
    w("")
    w("SIGNAL FUNNEL (all search months, before the model)")
    for k, v in counts_total.items():
        w(f"  {k}: {v}")
    w(f"  setups that passed geometry and R:R (training/test pool): {len(all_samples)}")
    w("")
    w("WALK-FORWARD MODEL FITS (month, train samples, fitted?, train hit rate, test setups)")
    for mth, ntr, fitted, br, nte in fit_info:
        w(f"  {mth}: train={ntr} fitted={fitted} base_rate={br:.3f} test_setups={nte}")
    w("")
    if not test_samples:
        w("No test samples.")
    else:
        w(f"OUT-OF-SAMPLE SETUPS: {len(test_samples)}")
        w("  expectancy per setup (fixed target, equal weight, ignores p):")
        w("    all setups      " + _stats([s["ret_fixed"] for s in test_samples]))
        for thr in (0.45, 0.55, 0.65):
            sub = [s for s in test_samples if s["p"] >= thr]
            w(f"    p >= {thr:.2f}     " + _stats([s["ret_fixed"] for s in sub]))
        sub = [s for s in test_samples if s["ev"] > 0]
        w("    EV > 0          " + _stats([s["ret_fixed"] for s in sub]))
        w("")
        p = np.array([s["p"] for s in test_samples]); yv = np.array([s["label"] for s in test_samples], float)
        base = np.array([s["base_rate"] for s in test_samples])
        w("PROBABILITY CALIBRATION (out-of-sample; p vs actual target-hit rate)")
        w(f"  Brier model={np.mean((p - yv) ** 2):.4f} vs train-base-rate={np.mean((base - yv) ** 2):.4f} "
          f"(lower is better); overall hit rate={yv.mean():.3f}, mean p={p.mean():.3f}")
        qs = np.quantile(p, np.linspace(0, 1, 6))
        for lo, hi in zip(qs[:-1], qs[1:]):
            idx = (p >= lo) & (p <= hi)
            if idx.sum():
                n = int(idx.sum())
                hits = int(yv[idx].sum())
                low, high = _wilson_interval(hits, n)
                w(f"  p in [{lo:.2f},{hi:.2f}] n={n:3d} mean p={p[idx].mean():.3f} "
                  f"target-first={hits}/{n} ({hits / n:.3f}; 95% Wilson [{low:.3f}, {high:.3f}])")
        w("  Wilson intervals describe binomial sampling uncertainty only; serially related trades "
          "can make them too narrow.")
        w("")
        w("PORTFOLIO SIMULATION ($100, 1x, caps: risk<=1%/trade, 40% notional/position, 50% total, "
          "3 open, 3% daily-loss and 10% drawdown breakers)")
        for variant in ("fixed", "hybrid"):
            res = run_portfolio(test_samples, variant, params, costs, mark_frames=mark_frames)
            out += _portfolio_block(variant, res, 100.0, params)
            if variant == "hybrid":
                hyb = res
            else:
                fix = res
        w("")
        w("RUNNERS (trades eligible for partial TP + trailing: trend-aligned, strength>=0.5, persistence>=12h)")
        taken = {id(t) for t in hyb["trades"]}
        rt = [t for t in hyb["trades"] if t["runner"]]
        if rt:
            rf = np.array([t["r_multiple_fixed"] for t in rt]); rh = np.array([t["r_multiple_hybrid"] for t in rt])
            w(f"  runner-eligible trades taken: {len(rt)}")
            w(f"  same entries, fixed target:   mean {rf.mean():+.2f}R, best {rf.max():+.2f}R, sum {rf.sum():+.2f}R")
            w(f"  same entries, runner exits:   mean {rh.mean():+.2f}R, best {rh.max():+.2f}R, sum {rh.sum():+.2f}R")
            w(f"  trades where the runner beat the fixed target: {(rh > rf).sum()}/{len(rt)}; "
              f"runner trades above +2R: {(rh > 2).sum()}")
        else:
            w("  no runner-eligible trades were taken")
    w("")
    w("This is a research backtest on the search partition. It is not evidence of an edge.")
    text = "\n".join(out)
    print(text)
    if args.out:
        with open(args.out, "x", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(f"Report written to {args.out}")


if __name__ == "__main__":
    main()
