"""Fit the win-probability model on the SEARCH partition only and save it as JSON.

    python scripts/train_trend_sr_prob.py --data data_kucoin

Validation and holdout are never loaded. Refuses to overwrite an existing file.
The saved model is a fixed snapshot: it does not learn while paper trading.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.trend_sr_live import DEFAULT_MODEL_PATH, save_model  # noqa: E402
from core.trend_sr_prob import (STRATEGY_FEATURE_VERSION, Costs, LogisticModel, Params,
                                generate_samples, non_target_expectation)  # noqa: E402
from core.research_data import complete_samples, select_splits, validated_splits  # noqa: E402
from core.research_provenance import research_identity  # noqa: E402
from evolve.splits import load_partition  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data_kucoin")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--out", default=DEFAULT_MODEL_PATH)
    args = ap.parse_args(argv)
    if os.path.realpath(args.out) == os.path.realpath(DEFAULT_MODEL_PATH):
        raise SystemExit("Refusing to write the active model path; choose a separate --out")
    if os.path.exists(args.out):
        raise SystemExit(f"Refusing to overwrite existing file: {args.out}")
    params, costs = Params(), Costs()
    splits = validated_splits(args.data, aligned=True)
    splits = select_splits(splits, args.symbols)
    if not splits:
        raise SystemExit("no symbols selected")
    months = next(iter(splits.values())).search
    pool = []
    for sym, split in sorted(splits.items()):
        df = load_partition(split, "search", warmup_bars=6000)
        samples, _ = generate_samples(df, sym, params, costs,
                                      start=months[0][0], end=months[-1][1])
        samples = complete_samples(samples, months[-1][1], params)
        pool += samples
        print(f"  {sym}: {len(samples)} setups", file=sys.stderr)
    X = np.array([s["features"] for s in pool], float)
    y = np.array([s["label"] for s in pool], float)
    model = LogisticModel().fit(X, y, min_samples=params.min_train_samples)
    non_target_r = non_target_expectation(pool)
    if not model.fitted or non_target_r is None:
        raise SystemExit("Insufficient training outcomes for a fitted target and non-target estimate")
    meta = {"partition": "search", "months": [f"{months[0][0]:%Y-%m}", f"{months[-1][1]:%Y-%m}"],
            "symbols": sorted(splits), "n_samples": int(len(y)), "hit_rate": float(y.mean()),
            "non_target_r": non_target_r, "probability_event": "target_first",
            "feature_version": STRATEGY_FEATURE_VERSION,
            "research_identity": research_identity(
                splits, params, costs,
                ["core/trend_sr_prob.py", "core/trend_sr_live.py", "core/htf_context.py",
                 "core/fills.py", "core/research_data.py", "evolve/splits.py",
                 "scripts/train_trend_sr_prob.py"],
                seed=None, window=(months[0][0], months[-1][1]),
                source_root=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_model(model, args.out, meta)
    print(f"samples={len(y)} hit rate={y.mean():.3f} fitted={model.fitted}")
    print(f"saved {args.out}. Search partition only; validation and holdout not loaded.")


if __name__ == "__main__":
    main()
