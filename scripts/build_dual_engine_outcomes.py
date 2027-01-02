"""Build one frozen-partition, independent-engine OHLCV outcome dataset.

This offline replay uses each paper engine's causal setup method and shared
gap-aware/strict-through exit fills. It never reads HOLDOUT and never writes a
model artifact or changes execution configuration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.dual_outcomes import OutcomeCosts, simulate_linear_outcome
from core.dual_probability import ENGINE_FEATURES
from core.liquidity_engines import (BreakoutRetestContinuationStrategy,
                                    LiquiditySweepReversalStrategy)
from core.research_data import require_grid_window, select_splits, validated_splits
from evolve.splits import load_partition
from core.strategies import Signal


ENGINE_TYPES = {
    "liquidity_sweep_reversal": LiquiditySweepReversalStrategy,
    "breakout_retest_continuation": BreakoutRetestContinuationStrategy,
}


def _stamp(value):
    return pd.Timestamp(value).isoformat()


def _json_scalar(value, *, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite numeric feature")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite numeric feature") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite numeric feature")
    return number


def build_rows(data_dir, *, partition, symbols=None, max_hold_minutes=30.0,
               costs=OutcomeCosts(), start=None, end=None):
    if partition not in {"search", "validation"}:
        raise ValueError("partition must be search or validation; HOLDOUT is unavailable")
    if not math.isfinite(float(max_hold_minutes)) or max_hold_minutes <= 0:
        raise ValueError("max_hold_minutes must be finite and positive")
    if max_hold_minutes % 5:
        raise ValueError("max_hold_minutes must be a multiple of the 5-minute candle interval")
    hold_bars = int(max_hold_minutes // 5)
    splits = select_splits(validated_splits(data_dir, aligned=True), symbols)
    rows = []
    data_hashes = {}
    for symbol, split in sorted(splits.items()):
        windows = split.search if partition == "search" else split.validation
        window_start, window_end = windows[0][0], windows[-1][1]
        eval_start = window_start if start is None else pd.Timestamp(start)
        eval_end = window_end if end is None else pd.Timestamp(end)
        if (eval_start.tzinfo is not None or eval_end.tzinfo is not None or
                eval_start < window_start or eval_end > window_end or eval_start >= eval_end):
            raise ValueError("evaluation window must be increasing UTC-naive and inside the frozen partition")
        if eval_start.value % pd.Timedelta(minutes=5).value or eval_end.value % pd.Timedelta(minutes=5).value:
            raise ValueError("evaluation window must align to 5-minute candles")
        frame = load_partition(split, partition, warmup_bars=1440)
        require_grid_window(frame.index, window_start, window_end)
        data_hashes[symbol] = hashlib.sha256(split.snapshot or b"").hexdigest()
        first_eligible = max(1440, int(frame.index.searchsorted(eval_start)))
        last_eligible = min(len(frame) - hold_bars - 1,
                            int(frame.index.searchsorted(eval_end, side="left")) - 1)
        for engine_id, strategy_type in ENGINE_TYPES.items():
            strategy = strategy_type(SimpleNamespace(mode="paper"))
            index = first_eligible
            while index <= last_eligible:
                decision_time = frame.index[index] + pd.Timedelta(minutes=5)
                if not (eval_start <= decision_time < eval_end):
                    index += 1
                    continue
                window = frame.iloc[max(0, index - strategy.lookback_bars + 1):index + 1]
                setup = strategy.analyze_for_symbol(window, symbol)
                if setup.signal not in (Signal.LONG, Signal.SHORT):
                    index += 1
                    continue

                direction = "LONG" if setup.signal == Signal.LONG else "SHORT"
                metadata = setup.metadata if isinstance(setup.metadata, dict) else {}
                if metadata.get("engine") != engine_id or metadata.get("direction") != direction:
                    raise ValueError(f"engine identity mismatch for {symbol} at {decision_time}")
                feature_time = pd.Timestamp(metadata.get("forecast_feature_time")) + pd.Timedelta(minutes=5)
                if feature_time > decision_time:
                    raise ValueError("forecast features occur after the decision/entry time")
                raw_features = metadata.get("forecast_features")
                if not isinstance(raw_features, dict):
                    raise ValueError(f"missing forecast feature snapshot for {engine_id}")
                features = {name: _json_scalar(raw_features.get(name), name=name)
                            for name in ENGINE_FEATURES[engine_id]
                            if name != "estimated_cost_bps"}
                features["estimated_cost_bps"] = costs.estimated_round_trip_bps

                result = simulate_linear_outcome(
                    frame, entry_index=index, side=direction.lower(),
                    entry_price=setup.entry_price, stop_price=setup.stop_loss,
                    target_price=setup.take_profit, costs=costs,
                    max_hold_bars=hold_bars)
                outcome_time = frame.index[result["exit_index"]] + pd.Timedelta(minutes=5)
                if outcome_time > window_end:
                    raise ValueError("resolved outcome crosses its frozen partition boundary")
                identity = "|".join((engine_id, symbol, direction, decision_time.isoformat(),
                                     str(metadata.get("setup_zone_id", ""))))
                digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
                rows.append({
                    "trade_id": f"historical-{digest}",
                    "setup_id": f"setup-{digest}",
                    "partition": partition,
                    "evaluation_window": [_stamp(eval_start), _stamp(eval_end)],
                    "engine": engine_id,
                    "symbol": symbol,
                    "direction": direction,
                    "regime": metadata.get("trend_4h"),
                    "feature_time": _stamp(feature_time),
                    "entry_time": _stamp(decision_time),
                    "outcome_time": _stamp(outcome_time),
                    "features": features,
                    "entry_price": float(setup.entry_price),
                    "stop_price": float(setup.stop_loss),
                    "target_price": float(setup.take_profit),
                    "exit_reason": result["exit_reason"],
                    "exit_reference_price": result["exit_reference_price"],
                    "exit_fill_price": result["exit_fill_price"],
                    "hold_minutes": result["hold_minutes"],
                    "gross_pnl_per_unit": result["gross_pnl_per_unit"],
                    "entry_fee_per_unit": result["entry_fee_per_unit"],
                    "entry_slippage_per_unit": result["entry_slippage_per_unit"],
                    "exit_fee_per_unit": result["exit_fee_per_unit"],
                    "exit_slippage_per_unit": result["exit_slippage_per_unit"],
                    "funding_cost_per_unit": result["funding_cost_per_unit"],
                    "net_pnl_per_unit": result["net_pnl_per_unit"],
                    "net_return": result["net_return"],
                    "net_r": result["net_r"],
                    "target_first": result["target_first"],
                    "stop_first": result["stop_first"],
                    "time_expiry": result["time_expiry"],
                    "net_profitable": result["net_profitable"],
                    "fill_model_version": "shared-stop-gap-strict-tp-v1",
                    "cost_assumptions": {
                        "entry_fee_rate": costs.taker_fee,
                        "exit_fee_rate": costs.taker_fee,
                        "entry_slippage_rate": costs.slippage,
                        "stop_or_time_exit_slippage_rate": costs.slippage,
                        "take_profit_slippage_rate": 0.0,
                        "funding_rate_per_8h": costs.funding_rate_per_8h,
                    },
                    "source_sha256": data_hashes[symbol],
                })
                # One non-overlapping candidate stream per symbol and engine.
                index = result["exit_index"] + 1
    rows.sort(key=lambda row: (row["entry_time"], row["engine"], row["symbol"]))
    return rows, data_hashes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data_kucoin")
    parser.add_argument("--partition", choices=("search", "validation"), required=True)
    parser.add_argument("--symbols", nargs="*", help="optional subset, e.g. BTC/USDT ETH/USDT")
    parser.add_argument("--max-hold-minutes", type=float, default=30.0)
    parser.add_argument("--taker-fee", type=float, default=0.0005)
    parser.add_argument("--slippage", type=float, default=0.0003)
    parser.add_argument("--funding-rate-per-8h", type=float, default=0.0)
    parser.add_argument("--start", help="optional UTC-naive 5-minute aligned partition subwindow start")
    parser.add_argument("--end", help="optional UTC-naive 5-minute aligned partition subwindow end")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    target = Path(args.out)
    if target.exists():
        parser.error(f"refusing to overwrite existing output: {target}")
    if bool(args.start) != bool(args.end):
        parser.error("--start and --end must be supplied together")
    costs = OutcomeCosts(args.taker_fee, args.slippage, args.funding_rate_per_8h)
    rows, hashes = build_rows(args.data, partition=args.partition, symbols=args.symbols,
                              max_hold_minutes=args.max_hold_minutes, costs=costs,
                              start=args.start, end=args.end)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({
        "partition": args.partition,
        "rows": len(rows),
        "source_sha256_by_symbol": hashes,
        "by_engine_direction": {
            f"{engine}:{direction}": sum(1 for row in rows
                                          if row["engine"] == engine and row["direction"] == direction)
            for engine in ENGINE_TYPES for direction in ("LONG", "SHORT")
        },
        "output": str(target),
        "holdout_read": False,
    }, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
