"""Per-trade log and leverage what-if for core/trend_sr_prob.py (SEARCH partition only).

Same walk-forward model fits and portfolio rules as research_trend_sr_prob.py.
Adds a per-trade log and a leverage comparison:
  * capped risk (<=1% equity per trade) at 1x, 10x, 20x, 30x
  * fixed margin $60 / $80 per trade at 10x, 20x, 30x on the SAME entries the
    capped 1x run took (isolated margin, liquidation checked on 5m bars)
The leverage rows use the fixed-target exits. Fixed-margin rows ignore the
daily-loss and drawdown breakers. Validation and holdout are never loaded.
Writes only --out / --csv and refuses to overwrite.

    python3 scripts/research_trend_sr_leverage.py --data data_kucoin
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.trend_sr_prob import (  # noqa: E402
    FEATURES, Costs, LogisticModel, Params, expected_value, generate_samples, run_portfolio,
    linear_gross_return, non_target_expectation,
)
from core.replay_accounting import liquidation_distance
from core.research_data import complete_samples, select_splits, validated_splits  # noqa: E402
from evolve.splits import load_partition  # noqa: E402

MARGINS = (60.0, 80.0)
LEVERAGES = (10.0, 20.0, 30.0)


def walk_forward(data, symbols, first_test_month, params, costs):
    """Same sample generation and monthly refits as research_trend_sr_prob.py."""
    splits = validated_splits(data, aligned=True)
    splits = select_splits(splits, symbols)
    if not splits:
        raise SystemExit("no symbols selected")
    months = next(iter(splits.values())).search
    bars5, pool, counts = {}, [], {}
    for sym, split in sorted(splits.items()):
        df = load_partition(split, "search", warmup_bars=6000)
        bars5[sym] = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close")}
        bars5[sym]["frame"] = df[["close"]]
        samples, c = generate_samples(df, sym, params, costs,
                                      start=months[0][0], end=months[-1][1])
        samples = complete_samples(samples, months[-1][1], params)
        pool += samples
        for k, v in c.items():
            counts[k] = counts.get(k, 0) + v
        print(f"  {sym}: {len(samples)} setups", file=sys.stderr)
    X = np.array([s["features"] for s in pool], float) if pool else np.zeros((0, len(FEATURES)))
    test = []
    for m in range(first_test_month, len(months)):
        m_start, m_end = pd.Timestamp(months[m][0]), pd.Timestamp(months[m][1])
        tr = [i for i, s in enumerate(pool)
              if s["decision_time"] < m_start and s["exit_time_fixed"] < m_start]
        te = [i for i, s in enumerate(pool) if m_start <= s["decision_time"] < m_end]
        if not te:
            continue
        y = np.array([pool[i]["label"] for i in tr], float)
        model = LogisticModel().fit(X[tr], y, min_samples=params.min_train_samples)
        non_target_r = non_target_expectation([pool[i] for i in tr])
        if not model.fitted or non_target_r is None:
            continue
        for i, p in zip(te, model.predict(X[te])):
            s = dict(pool[i])
            s["p"] = float(p)
            s["ev"] = expected_value(float(p), s["net_rr"], non_target_r)
            test.append(s)
    return test, bars5, counts, months, len(pool)


def trade_detail(t, variant, b, costs):
    """Entry/exit fills, price move, stop distance, MFE and MAE for one trade.
    Fill rules mirror core.trend_sr_prob.net_return. MFE/MAE span the entry bar
    to the exit bar inclusive, measured from the entry fill."""
    side, e5, k = t["side"], t["e5"], t[f"k_{variant}"]
    entry = t["entry_open"] * (1 + side * costs.slippage)
    exit_px = gross = 0.0
    for w, ref, reason in t[f"parts_{variant}"]:
        fill = ref if reason in ("TP", "STOP") else ref * (1 - side * costs.slippage)
        exit_px += w * fill
        gross += w * linear_gross_return(side, entry, fill)
    hi = float(b["high"][e5:k + 1].max())
    lo = float(b["low"][e5:k + 1].min())
    mfe = (hi / entry - 1.0) if side == 1 else (1.0 - lo / entry)
    mae = (1.0 - lo / entry) if side == 1 else (hi / entry - 1.0)
    return {"entry": entry, "exit": exit_px, "move": gross, "mfe": mfe, "mae": mae,
            "sl": t["stop_frac"]}


def liquidated(t, entry, b, lev, mmr, costs=Costs()):
    """Isolated-margin liquidation on the fixed-target path. The liquidation
    price uses the isolated replay boundary with modeled costs. A stop before the
    liquidation price saves the trade; a gap or a stop beyond it does not. On
    the exit bar a non-stop exit that touched the level counts as liquidated."""
    side, e5, k = t["side"], t["e5"], t["k_fixed"]
    distance = liquidation_distance(lev, mmr, side=side,
        entry_cost_rate=costs.fee, exit_cost_rate=costs.fee + costs.slippage)
    liq = entry * (1 - side * distance)
    if liq <= 0:
        return False
    for j in range(e5, k + 1):
        hit = b["low"][j] <= liq if side == 1 else b["high"][j] >= liq
        if not hit:
            continue
        if j < k:
            return True
        _, ref, reason = t["parts_fixed"][-1]
        if reason == "STOP":
            return ref <= liq if side == 1 else ref >= liq
        return True
    return False


def log_rows(trades, variant, bars5, costs):
    rows = []
    for n, t in enumerate(trades, 1):
        d = trade_detail(t, variant, bars5[t["symbol"]], costs)
        notional = t["notional"]
        reason = t["reason_fixed"] if variant == "fixed" else t["reasons_hybrid"]
        rows.append({
            "n": n, "variant": variant, "symbol": t["symbol"],
            "side": "LONG" if t["side"] == 1 else "SHORT",
            "entry_time": t["entry_time"], "exit_time": t[f"exit_time_{variant}"],
            "exit_reason": reason, "entry_px": d["entry"], "exit_px": d["exit"],
            "move_pct": 100 * d["move"], "sl_pct": 100 * d["sl"],
            "mfe_pct": 100 * d["mfe"], "mae_pct": 100 * d["mae"],
            "notional": notional, "margin": notional, "leverage": 1.0,
            "fees": notional * 2 * costs.fee, "gross": notional * d["move"],
            "net": notional * t[f"ret_{variant}"], "p": t["p"], "risk_frac": t["risk_frac"],
        })
    return rows


def summary_lines(name, rows, res, start=100.0):
    if not rows:
        return [f"  [{name}] no trades executed"]
    net = np.array([r["net"] for r in rows])
    mv = np.array([r["move_pct"] for r in rows])
    win = net > 0
    curve = np.array([e for _, e in res["curve"]], float)
    peak = np.maximum.accumulate(curve)
    dd = float(((peak - curve) / peak).max())

    def mean(a):
        return float(a.mean()) if len(a) else 0.0
    return [
        f"  [{name}] executed={len(rows)} wins={int(win.sum())} losses={int((~win).sum())} "
        f"win rate={100 * win.mean():.1f}%",
        f"    avg win  ${mean(net[win]):+.3f}  avg price move {mean(mv[win]):+.3f}%",
        f"    avg loss ${mean(net[~win]):+.3f}  avg price move {mean(mv[~win]):+.3f}%",
        f"    gross ${sum(r['gross'] for r in rows):+.2f}  fees ${sum(r['fees'] for r in rows):.2f}  "
        f"net ${net.sum():+.2f} ({100 * net.sum() / start:+.2f}% of ${start:.0f})  "
        f"max DD (closed trades) {100 * dd:.2f}%  end equity ${res['end_equity']:.2f}",
        f"    skipped by portfolio rules: {res['skips']}  halted: {res['halted']}",
    ]


def table_lines(rows):
    hdr = (f"{'#':>3} {'symbol':<10} {'side':<5} {'entry time':<11} {'exit time':<11} {'exit':<10} "
           f"{'entry px':>11} {'exit px':>11} {'move%':>7} {'SL%':>6} {'MFE%':>6} {'MAE%':>6} "
           f"{'notional':>9} {'margin':>8} {'fees':>6} {'gross':>8} {'net':>8}")
    out = [hdr]
    for r in rows:
        out.append(
            f"{r['n']:>3} {r['symbol']:<10} {r['side']:<5} {r['entry_time']:%m-%d %H:%M} "
            f"{r['exit_time']:%m-%d %H:%M} {r['exit_reason']:<10} {r['entry_px']:>11.6g} "
            f"{r['exit_px']:>11.6g} {r['move_pct']:>+7.2f} {r['sl_pct']:>6.2f} {r['mfe_pct']:>6.2f} "
            f"{r['mae_pct']:>6.2f} {r['notional']:>9.2f} {r['margin']:>8.2f} {r['fees']:>6.3f} "
            f"{r['gross']:>+8.3f} {r['net']:>+8.3f}")
    return out


def scenario(trades, bars5, costs, lev, mmr, margin_fn, start=100.0):
    """Re-score `trades` (fixed-target exits) with the given sizing, isolated
    margin and liquidation. A trade is skipped when free equity < its margin."""
    equity = peak = start
    state = {"dd": 0.0}
    open_pos = []
    n = wins = liqs = skipped = 0
    fees = 0.0

    def settle(ts):
        nonlocal equity, peak
        for q in sorted([q for q in open_pos if q["exit"] <= ts], key=lambda q: q["exit"]):
            open_pos.remove(q)
            equity += q["pnl"]
            peak = max(peak, equity)
            if peak > 0:
                state["dd"] = max(state["dd"], (peak - equity) / peak)

    for t in sorted(trades, key=lambda q: q["entry_time"]):
        settle(t["entry_time"])
        if equity <= 0:
            break
        margin, notional = margin_fn(t)
        free = equity - sum(q["margin"] for q in open_pos)
        if margin <= 0 or margin > free:
            skipped += 1
            continue
        entry = t["entry_open"] * (1 + t["side"] * costs.slippage)
        if liquidated(t, entry, bars5[t["symbol"]], lev, mmr, costs):
            pnl = -margin - notional * costs.fee
            fees += notional * costs.fee
            liqs += 1
        else:
            pnl = notional * t["ret_fixed"]
            fees += notional * 2 * costs.fee
        n += 1
        wins += pnl > 0
        open_pos.append({"exit": t["exit_time_fixed"], "pnl": pnl, "margin": margin})
    settle(pd.Timestamp.max)
    return {"n": n, "wins": wins, "liqs": liqs, "skipped": skipped, "fees": fees,
            "net": equity - start, "dd": state["dd"], "end": equity, "bust": equity <= 0}


def leverage_lines(test, base_trades, bars5, params, costs, mmr):
    out = [f"{'scenario':<34} {'trades':>6} {'skip':>4} {'liq':>3} {'win%':>5} {'fees$':>8} "
           f"{'net$':>9} {'net%':>8} {'maxDD%':>7} {'end$':>9}"]

    def add(label, r):
        wr = 100 * r["wins"] / r["n"] if r["n"] else 0.0
        out.append(f"{label:<34} {r['n']:>6} {r['skipped']:>4} {r['liqs']:>3} {wr:>5.1f} "
                   f"{r['fees']:>8.2f} {r['net']:>+9.2f} {r['net']:>+8.2f} {100 * r['dd']:>7.2f} "
                   f"{r['end']:>9.2f}" + ("  BUST" if r["bust"] else ""))

    for lev in (1.0,) + LEVERAGES:
        res = run_portfolio(test, "fixed", params, costs, leverage=lev)
        add(f"capped risk 1%/trade, {lev:.0f}x",
            scenario(res["trades"], bars5, costs, lev, mmr,
                     lambda t, lev=lev: (t["notional"] / lev, t["notional"])))
    for m in MARGINS:
        for lev in LEVERAGES:
            add(f"${m:.0f} margin x {lev:.0f}x (${m * lev:,.0f})",
                scenario(base_trades, bars5, costs, lev, mmr,
                         lambda t, m=m, lev=lev: (m, m * lev)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data_kucoin")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--first-test-month", type=int, default=4)
    ap.add_argument("--mmr", type=float, default=0.005,
                    help="assumed maintenance margin rate for liquidation (default 0.5%%)")
    ap.add_argument("--out", help="report file (refuses to overwrite)")
    ap.add_argument("--csv", help="per-trade log CSV (refuses to overwrite)")
    args = ap.parse_args(argv)
    for path in (args.out, args.csv):
        if path and os.path.exists(path):
            raise SystemExit(f"Refusing to overwrite existing file: {path}")

    params, costs = Params(), Costs()
    test, bars5, counts, months, pool_n = walk_forward(
        args.data, args.symbols, args.first_test_month, params, costs)
    out = []
    w = out.append
    w("TREND/S-R/PROBABILITY: PER-TRADE LOG + LEVERAGE WHAT-IF (search partition only)")
    w(f"Search months {months[0][0]:%Y-%m} .. {months[-1][0]:%Y-%m}; test months start at index "
      f"{args.first_test_month}. Validation and holdout not loaded.")
    w(f"Costs: fee {costs.fee} per side, slippage {costs.slippage}. Liquidation assumes isolated "
      f"margin, maintenance margin rate {args.mmr:.3%}. Whale flow: neutral stub (untested).")
    w("")
    w("SIGNAL FUNNEL")
    for k, v in counts.items():
        w(f"  {k}: {v}")
    w(f"  setups that passed geometry and R:R: {pool_n}")
    w(f"  out-of-sample setups evaluated by the model: {len(test)}")
    results = {v: run_portfolio(test, v, params, costs,
                               mark_frames={s: b["frame"] for s, b in bars5.items()})
               for v in ("fixed", "hybrid")}
    rows = {v: log_rows(results[v]["trades"], v, bars5, costs) for v in results}
    for v in results:
        sk = sum(results[v]["skips"].values())
        w(f"  [{v}] skipped by model/portfolio rules: {sk}, executed: {len(rows[v])}")
    w("")
    w("CAPPED-RISK RESULTS ($100, 1x)")
    for v in ("fixed", "hybrid"):
        out += summary_lines(v, rows[v], results[v])
    rt = [t for t in results["hybrid"]["trades"] if t["runner"]]
    w("")
    w("RUNNER VS FIXED TARGET")
    if rt:
        rf = np.array([t["r_multiple_fixed"] for t in rt])
        rh = np.array([t["r_multiple_hybrid"] for t in rt])
        w(f"  runner-eligible trades taken: {len(rt)}")
        w(f"  fixed target: sum {rf.sum():+.2f}R mean {rf.mean():+.2f}R")
        w(f"  runner exits: sum {rh.sum():+.2f}R mean {rh.mean():+.2f}R")
    else:
        w("  no runner-eligible trades were taken")
    w(f"  whole-portfolio net: fixed ${sum(r['net'] for r in rows['fixed']):+.2f} vs "
      f"hybrid ${sum(r['net'] for r in rows['hybrid']):+.2f}")
    for v in ("fixed", "hybrid"):
        w("")
        w(f"PER-TRADE LOG [{v}] (move% = price move after slippage, signed for the trade side; "
          f"MFE/MAE from entry fill; fees = 2 x fee x notional; capped run at 1x so margin = notional)")
        out += table_lines(rows[v])
    w("")
    w("LEVERAGE WHAT-IF (fixed-target exits; same model, search months only)")
    w("  capped rows re-run the portfolio with leverage raising only the notional cap;")
    w("  $-margin rows re-size the SAME entries as the capped 1x run, no breakers, trades skipped "
      "when free equity < margin")
    out += ["  " + line for line in leverage_lines(test, results["fixed"]["trades"], bars5,
                                                   params, costs, args.mmr)]
    w("")
    w("Research backtest on the search partition. It is not evidence of an edge.")
    text = "\n".join(out)
    print(text)
    if args.out:
        with open(args.out, "x", encoding="utf-8") as fh:
            fh.write(text + "\n")
    if args.csv:
        allrows = rows["fixed"] + rows["hybrid"]
        if allrows:
            with open(args.csv, "x", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(allrows[0]))
                wr.writeheader()
                wr.writerows(allrows)


if __name__ == "__main__":
    main()
