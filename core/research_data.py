"""Fail-closed coverage checks for offline research consumers only."""
from pathlib import Path
import os

import pandas as pd

from core.data_coverage import coverage_for_file
from evolve.splits import DataSplit, _symbol, _timestamps, month_windows, load_partition, windows_for


def require_eligible_file(path):
    """Reject invalid or incomplete histories before any research reader runs."""
    result = coverage_for_file(str(path))
    if not result.eligible_for_splits:
        raise ValueError(f"Ineligible research history {path}: {', '.join(result.reasons) or result.status}")
    return result


def validated_splits(data_dir, *, aligned=False):
    paths = sorted(Path(data_dir).glob("*_5m.csv"))
    if not paths:
        raise ValueError(f"No *_5m.csv files in {data_dir}")
    splits = {}
    for path in paths:
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            snapshot = stream.read()
            after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"History changed while reading {path}")
        coverage = coverage_for_file(str(path), snapshot=snapshot)
        if not coverage.eligible_for_splits:
            raise ValueError(f"Ineligible research history {path}: {', '.join(coverage.reasons) or coverage.status}")
        windows = month_windows(_timestamps(snapshot))
        if len(windows) < 14:
            raise ValueError(f"Insufficient research months: {path}")
        symbol = _symbol(str(path))
        splits[symbol] = DataSplit(symbol, str(path), tuple(windows[:10]), tuple(windows[10:12]),
                                   tuple(windows[-2:]), snapshot)
    if len(splits) != len(paths):
        raise ValueError("Research history symbols are missing or collide")
    if aligned and len({s.search for s in splits.values()}) != 1:
        raise ValueError("Pooled research requires identical search windows for all symbols")
    return splits


def partition_for_window(split, start, end, *, search_only=False):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.tzinfo is not None or end.tzinfo is not None or start >= end:
        raise ValueError("Use an increasing UTC-naive research window")
    for name in (("search",) if search_only else ("search", "validation", "holdout")):
        windows = windows_for(split, name)
        if windows[0][0] <= start and end <= windows[-1][1]:
            return name
    raise ValueError("Requested window must lie within one frozen research partition")


def require_grid_window(index, start, end):
    """Check an arbitrary half-open 5-minute window without filling gaps."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.tzinfo is not None or end.tzinfo is not None or start >= end:
        raise ValueError("Use an increasing UTC-naive research window")
    step = pd.Timedelta(minutes=5)
    if start.value % step.value or end.value % step.value:
        raise ValueError("Research window must align to 5-minute candles")
    actual = index[(index >= start) & (index < end)]
    if len(actual) != int((end - start) // step) or not actual.equals(pd.date_range(start, end, freq=step, inclusive="left")):
        raise ValueError("Incomplete candles in requested research window")


def load_research_window(data_dir, symbols, start, end, *, search_only=False):
    splits = validated_splits(data_dir)
    frames = {}
    for raw in symbols:
        base = raw.split("/")[0].split(":")[0].upper()
        symbol = f"{base}/USDT"
        if symbol not in splits:
            raise ValueError(f"Missing research symbol: {symbol}")
        split = splits[symbol]
        partition = partition_for_window(split, start, end, search_only=search_only)
        frame = load_partition(split, partition, warmup_bars=6000)
        require_grid_window(frame.index, start, end)
        frames[symbol] = frame.loc[frame.index < pd.Timestamp(end)].copy()
    return frames


def complete_samples(samples, end, params):
    """Exclude labels that could have been truncated at the data boundary."""
    horizon = max(params.max_hold_bars_5m, params.runner_hold_bars_5m)
    cutoff = pd.Timestamp(end) - pd.Timedelta(minutes=5 * (horizon + 1))
    return [s for s in samples if s["decision_time"] < cutoff]


def select_splits(splits, symbols):
    if not symbols:
        return splits
    missing = set(symbols) - set(splits)
    if missing:
        raise ValueError(f"Missing requested research symbols: {sorted(missing)}")
    return {key: splits[key] for key in symbols}
