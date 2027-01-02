"""Compare the current daily trend filter with a research-only bypass.

Search supplies training and validation is read once for a frozen assessment.
The holdout's OHLCV fields are never loaded. No thresholds are tuned here.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.research_data import complete_samples, select_splits, validated_splits
from core.trend_sr_prob import (Costs, LogisticModel, Params, expected_value,
                                generate_samples, non_target_expectation)
from evolve.splits import load_partition


def _returns(samples):
    values = [float(sample["ret_fixed"]) for sample in samples
              if math.isfinite(float(sample["ret_fixed"]))]
    if not values:
        return "n=0"
    return (f"n={len(values)} mean={np.mean(values) * 1e4:+.1f}bps "
            f"median={np.median(values) * 1e4:+.1f}bps "
            f"target_first={np.mean([s['label'] for s in samples]):.3f}")


def _take(sample, probability, params, non_target_r):
    required = params.p_counter if sample["align1"] == -1 else params.p_min
    return probability >= required and expected_value(
        probability, sample["net_rr"], non_target_r) > 0


def _evaluate_variant(name, allow_countertrend, train, validation, params):
    out = [f"## {name}", ""]
    fit_rows = [sample for sample in train if sample["exit_time_fixed"] < validation[0]["decision_time"]]
    train_counts = {"LONG": sum(s["side"] == 1 for s in fit_rows),
                    "SHORT": sum(s["side"] == -1 for s in fit_rows)}
    out += [f"SEARCH resolved training samples: {len(fit_rows)}",
            f"SEARCH direction counts: {train_counts}",
            f"VALIDATION generated/resolved samples: {len(validation)}",
            f"VALIDATION fixed-outcome all-candidate result: {_returns(validation)}", ""]
    if len(fit_rows) < params.min_train_samples:
        out.append(f"Model not fitted: {len(fit_rows)} is below minimum {params.min_train_samples}.")
        return out

    model = LogisticModel().fit(
        np.asarray([s["features"] for s in fit_rows], float),
        np.asarray([s["label"] for s in fit_rows], float),
        min_samples=params.min_train_samples,
    )
    non_target_r = non_target_expectation(fit_rows)
    if not model.fitted or non_target_r is None:
        out.append("Model not fitted: insufficient class/outcome variation in SEARCH rows.")
        return out
    if not validation:
        out.append("No fully resolved VALIDATION samples.")
        return out

    probabilities = model.predict(np.asarray([s["features"] for s in validation], float))
    labels = np.asarray([s["label"] for s in validation], float)
    brier = float(np.mean((probabilities - labels) ** 2))
    baseline = float(np.mean((float(model.base_rate) - labels) ** 2))
    out += [f"SEARCH base rate: {model.base_rate:.4f}",
            f"Conditional non-target mean R (SEARCH): {non_target_r:.4f}",
            f"VALIDATION Brier: {brier:.4f}; constant SEARCH base-rate Brier: {baseline:.4f}",
            f"VALIDATION p min/median/mean/max: {probabilities.min():.4f} / "
            f"{np.median(probabilities):.4f} / {probabilities.mean():.4f} / "
            f"{probabilities.max():.4f}", ""]

    accepted = []
    by_direction = {"LONG": [], "SHORT": []}
    by_trigger = {"sweep": [], "breakout": []}
    for sample, probability in zip(validation, probabilities):
        if _take(sample, float(probability), params, non_target_r):
            accepted.append(sample)
            by_direction["LONG" if sample["side"] == 1 else "SHORT"].append(sample)
            by_trigger[sample["trigger_5m"]].append(sample)
    out += [f"VALIDATION unchanged probability+EV gates accepted: {len(accepted)}",
            f"Accepted fixed outcomes: {_returns(accepted)}"]
    for group, values in (("LONG", by_direction["LONG"]), ("SHORT", by_direction["SHORT"]),
                          ("sweep", by_trigger["sweep"]),
                          ("breakout", by_trigger["breakout"])):
        out.append(f"  accepted {group}: {_returns(values)}")
    out += ["", "Probability here is an uncalibrated logistic estimate unless its "
            "validation Brier improves on the SEARCH base-rate baseline; even that "
            "single-window comparison is not production approval.", ""]
    return out


def run(data_dir="data_kucoin", symbols=None):
    splits = select_splits(validated_splits(data_dir, aligned=True), symbols)
    if not splits:
        raise ValueError("no symbols selected")
    first = next(iter(splits.values()))
    search_start, search_end = first.search[0][0], first.search[-1][1]
    validation_start, validation_end = first.validation[0][0], first.validation[-1][1]
    params, costs = Params(), Costs()
    result = ["# Frozen trend-filter validation comparison", "",
              f"Symbols: {', '.join(sorted(splits))}",
              f"SEARCH: {search_start} to {search_end}; VALIDATION: "
              f"{validation_start} to {validation_end}",
              "HOLDOUT outcomes were not loaded or evaluated.",
              "The countertrend bypass is an offline-only experiment. No production "
              "threshold or risk setting is changed.", ""]
    variants = {"Current daily trend filter": False,
                "Research-only countertrend bypass": True}
    samples_by_variant = {}
    for label, allow_countertrend in variants.items():
        train, validation = [], []
        for symbol, split in sorted(splits.items()):
            search_frame = load_partition(split, "search", warmup_bars=6000)
            search_samples, _ = generate_samples(
                search_frame, symbol, params, costs,
                start=search_start, end=search_end,
                allow_countertrend=allow_countertrend,
            )
            train.extend(complete_samples(search_samples, validation_start, params))
            validation_frame = load_partition(split, "validation", warmup_bars=6000)
            validation_samples, _ = generate_samples(
                validation_frame, symbol, params, costs,
                start=validation_start, end=validation_end,
                allow_countertrend=allow_countertrend,
            )
            validation.extend(complete_samples(validation_samples, validation_end, params))
        train.sort(key=lambda sample: (sample["decision_time"], sample["symbol"]))
        validation.sort(key=lambda sample: (sample["decision_time"], sample["symbol"]))
        samples_by_variant[label] = (train, validation)
        result.extend(_evaluate_variant(label, allow_countertrend, train, validation, params))
    return "\n".join(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data_kucoin")
    parser.add_argument("--symbols", nargs="*", help="optional subset, e.g. BTC/USDT ETH/USDT SOL/USDT")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    report = run(args.data, args.symbols)
    if args.out:
        target = Path(args.out)
        if target.exists():
            parser.error(f"refusing to overwrite existing report: {target}")
        target.write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
