"""Read-only coverage/thin-history diagnostics for *_5m.csv symbol datasets.

Classifies each file by calendar continuity and by whether it has enough fully
covered UTC calendar months for the frozen 14-month evolution split contract
(``evolve/splits.py`` is imported read-only; it is never modified). Missing
expected symbols are reported explicitly as missing/requires-access and are
never fabricated. No network calls are made.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import glob
import io
import os
import re
from typing import Iterable

import pandas as pd
import numpy as np

from evolve.splits import _timestamps as split_timestamps, month_windows

DEFAULT_REQUIRED_MONTHS = 14
DEFAULT_MIN_COVERAGE = 0.98


def normalize_symbol(value: str) -> str:
    """Map 'RIVER/USDT', 'RIVER_USDT', 'RIVER_USDT:USDT' or 'RIVER' to BASE/USDT."""
    text = str(value).strip().upper()
    if "/" in text:
        base = text.split("/")[0]
    elif "_" in text:
        base = text.split("_")[0]
    else:
        base = text
    return f"{base}/USDT"


def symbol_from_filename(path: str) -> str:
    stem = os.path.basename(path)
    if stem.endswith("_5m.csv"):
        stem = stem[:-len("_5m.csv")]
    else:
        stem = os.path.splitext(stem)[0]
    return normalize_symbol(stem)


@dataclass(frozen=True)
class SymbolCoverage:
    symbol: str
    path: str | None
    rows: int
    unique_rows: int
    duplicates: int
    first_utc: str | None
    last_utc: str | None
    span_days: float
    expected_bars: int
    missing_bars: int
    coverage_pct: float
    gap_count: int
    max_gap_minutes: float
    covered_months: int
    month_labels: tuple[str, ...]
    eligible_for_splits: bool
    status: str
    reasons: tuple[str, ...]
    requires_access: bool = False

    def as_dict(self) -> dict:
        data = asdict(self)
        data["month_labels"] = ",".join(self.month_labels)
        data["reasons"] = "; ".join(self.reasons)
        return data


def _empty(symbol: str, path: str | None, reasons: tuple[str, ...], *, status: str,
           requires_access: bool = False) -> SymbolCoverage:
    return SymbolCoverage(symbol=symbol, path=path, rows=0, unique_rows=0, duplicates=0,
                          first_utc=None, last_utc=None, span_days=0.0, expected_bars=0,
                          missing_bars=0, coverage_pct=0.0, gap_count=0, max_gap_minutes=0.0,
                          covered_months=0, month_labels=(), eligible_for_splits=False,
                          status=status, reasons=reasons, requires_access=requires_access)


def coverage_for_frame(timestamps, *, symbol: str = "", path: str | None = None,
                       base_step: str | pd.Timedelta = "5min",
                       required_months: int = DEFAULT_REQUIRED_MONTHS,
                       min_coverage: float = DEFAULT_MIN_COVERAGE) -> SymbolCoverage:
    """Measure continuity and fully covered calendar months for timestamp values."""
    base = pd.Timedelta(base_step)
    if pd.isna(base) or base <= pd.Timedelta(0):
        raise ValueError("base_step must be positive")
    if required_months < 1 or not 0 < min_coverage <= 1:
        raise ValueError("invalid coverage requirements")
    raw = list(timestamps)
    try:
        non_utc = False
        if isinstance(timestamps, pd.DatetimeIndex):
            idx = timestamps
            non_utc = idx.tz is not None and any(
                t.utcoffset().total_seconds() != 0 for t in idx if not pd.isna(t))
        else:
            # Reject mixed naive and offset-aware conventions before UTC conversion.
            conventions = set()
            for value in raw:
                if pd.isna(value):
                    raise ValueError("missing timestamp")
                stamp = pd.Timestamp(value)
                if pd.isna(stamp):
                    raise ValueError("missing timestamp")
                conventions.add(None if stamp.tzinfo is None else stamp.utcoffset())
            if len(conventions) > 1:
                return _empty(symbol, path, ("inconsistent_timezone",), status="invalid_timestamps")
            non_utc = any(offset is not None and offset.total_seconds() != 0 for offset in conventions)
            idx = pd.DatetimeIndex(pd.to_datetime(raw, utc=True, errors="raise", format="mixed"))
        if idx.hasnans:
            raise ValueError("missing timestamp")
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        idx = idx.as_unit("ns")
    except (ValueError, TypeError, OverflowError):
        return _empty(symbol, path, ("invalid_timestamp",), status="invalid_timestamps")
    if len(idx) == 0:
        return _empty(symbol, path, ("no_rows",), status="thin")
    rows = int(len(idx))
    if bool((idx.asi8 % base.value != 0).any()):
        return _empty(symbol, path, ("off_grid_timestamps",), status="invalid_timestamps")
    ordered = idx.is_monotonic_increasing
    unique = idx.drop_duplicates().sort_values()
    duplicates = rows - len(unique)
    first, last = pd.Timestamp(unique[0]), pd.Timestamp(unique[-1])
    span = last - first
    expected = max(1, int(span // base) + 1)
    missing = max(0, expected - len(unique))
    coverage_pct = min(100.0, 100.0 * len(unique) / expected)
    diffs = pd.Series(unique).diff().dropna()
    gaps = diffs[diffs > base]
    gap_count = int(len(gaps))
    max_gap_min = float(gaps.max() / pd.Timedelta("1min")) if gap_count else 0.0
    # The split helper establishes calendar bounds, but does not inspect gaps.
    # Count a month only when every expected grid point is present.
    windows = []
    month = first.normalize().replace(day=1)
    if first != month:
        month += pd.DateOffset(months=1)
    while month <= last:
        end = month + pd.DateOffset(months=1)
        expected_month = int((end - month) // base)
        actual_month = int(((unique >= month) & (unique < end)).sum())
        if (end - month) % base == pd.Timedelta(0) and actual_month == expected_month:
            windows.append((month, end))
        month = end
    labels = tuple(start.strftime("%Y-%m") for start, _ in windows)
    covered = len(windows)
    # Match the frozen splitter's actual calendar windows and selection rules.
    # Its calendar bounds alone do not establish candle completeness.
    windows = month_windows(unique)
    selected = (windows[:10] + windows[10:12] + windows[-2:]) if len(windows) >= 14 else []
    incomplete = []
    for start, end in selected:
        left, right = unique.searchsorted(start), unique.searchsorted(end)
        aligned = (start.value % base.value == 0 and (end - start) % base == pd.Timedelta(0))
        expected_window = int((end - start) // base)
        if not aligned or right - left != expected_window:
            incomplete.append(start.strftime("%Y-%m"))
    eligible = (covered >= int(required_months) and len(windows) >= 14
                and not incomplete and not duplicates and ordered and not non_utc
                and coverage_pct >= min_coverage * 100)

    reasons = []
    if duplicates:
        reasons.append(f"duplicate_timestamps:{duplicates}")
    if missing:
        reasons.append(f"missing_bars:{missing}")
    if coverage_pct < min_coverage * 100.0:
        reasons.append(f"coverage_{coverage_pct:.2f}pct_below_{min_coverage * 100:.2f}pct")
    if covered < int(required_months):
        reasons.append(f"only_{covered}_of_{required_months}_fully_covered_months")
    if len(windows) < 14:
        reasons.append("insufficient_frozen_split_windows")
    if incomplete:
        reasons.append("incomplete_split_windows:" + ",".join(incomplete))
    if not ordered:
        reasons.append("unsorted_timestamps")
    if non_utc:
        reasons.append("non_utc_split_timestamps")
    status = "ok" if (covered >= int(required_months) and not missing and not duplicates
                      and ordered and coverage_pct >= min_coverage * 100) else "thin"
    return SymbolCoverage(
        symbol=symbol, path=path, rows=rows, unique_rows=int(len(unique)), duplicates=duplicates,
        first_utc=first.strftime("%Y-%m-%d %H:%M"), last_utc=last.strftime("%Y-%m-%d %H:%M"),
        span_days=float(span / pd.Timedelta("1D")), expected_bars=int(expected),
        missing_bars=int(missing), coverage_pct=float(coverage_pct), gap_count=gap_count,
        max_gap_minutes=max_gap_min, covered_months=covered, month_labels=labels,
        eligible_for_splits=bool(eligible), status=status, reasons=tuple(reasons),
    )


def coverage_for_file(path: str, *, snapshot=None, **kwargs) -> SymbolCoverage:
    """Measure timestamps and require valid OHLCV for historical eligibility."""
    symbol = kwargs.pop("symbol", None) or symbol_from_filename(path)
    frame = pd.read_csv(io.BytesIO(snapshot) if snapshot is not None else path)
    if "timestamp" not in frame:
        return _empty(symbol, path, ("missing_timestamp_column",), status="invalid_history")
    columns = ["open", "high", "low", "close", "volume"]
    if not all(c in frame for c in columns):
        return _empty(symbol, path, ("incomplete_ohlcv_columns",), status="invalid_history")
    result = coverage_for_frame(frame["timestamp"], symbol=symbol, path=path, **kwargs)
    if result.eligible_for_splits:
        # The frozen reader parses CSV timestamps with its own conventions.
        # A file it cannot read cannot be eligible, even if mixed parsing works here.
        try:
            frozen_index = split_timestamps(snapshot if snapshot is not None else path)
            if len(frozen_index) != len(frame):
                raise ValueError("timestamp count differs")
        except (ValueError, TypeError, OverflowError):
            return replace(result, status="invalid_timestamps", eligible_for_splits=False,
                           reasons=result.reasons + ("split_timestamp_parse_error",))
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    o, h, l, c, v = values.T
    if (not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (v < 0).any()
            or (h < np.maximum(o, c)).any() or (l > np.minimum(o, c)).any() or (h < l).any()):
        return replace(result, status="invalid_history", eligible_for_splits=False,
                       reasons=result.reasons + ("invalid_ohlcv",))
    if result.status not in ("invalid_timestamps", "thin", "ok"):
        return result
    if len(frame) and result.status != "invalid_timestamps":
        last = pd.to_datetime(frame["timestamp"], utc=True, format="mixed").max()
        if last + pd.Timedelta(kwargs.get("base_step", "5min")) > pd.Timestamp.now(tz="UTC"):
            return replace(result, status="invalid_history", eligible_for_splits=False,
                           reasons=result.reasons + ("incomplete_latest_bar",))
    return result


def scan_data_dir(data_dir: str, *, expected_symbols: Iterable[str] = (),
                  required_months: int = DEFAULT_REQUIRED_MONTHS,
                  min_coverage: float = DEFAULT_MIN_COVERAGE,
                  base_step: str | pd.Timedelta = "5min") -> list[SymbolCoverage]:
    """Scan *_5m.csv files and append explicit missing entries for expected symbols."""
    if not os.path.isdir(data_dir):
        raise ValueError(f"data directory not found: {data_dir}")
    paths = sorted(glob.glob(os.path.join(data_dir, "*_5m.csv")))
    if not paths:
        raise ValueError(f"no *_5m.csv files in {data_dir}")
    found = []
    for path in paths:
        found.append(coverage_for_file(path, required_months=required_months,
                                       min_coverage=min_coverage, base_step=base_step))
    present = {entry.symbol for entry in found}
    for raw in expected_symbols:
        symbol = normalize_symbol(raw)
        if symbol not in present:
            found.append(_empty(symbol, None, ("not_present_in_local_data",),
                               status="missing_data", requires_access=True))
    return sorted(found, key=lambda entry: entry.symbol)


def render_markdown(entries: list[SymbolCoverage], *, data_dir: str,
                    required_months: int, min_coverage: float,
                    generated_at: str | None = None) -> str:
    generated_at = generated_at or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    ok = sum(1 for e in entries if e.status == "ok")
    thin = sum(1 for e in entries if e.status == "thin")
    missing = sum(1 for e in entries if e.status == "missing_data")
    invalid = sum(1 for e in entries if e.status.startswith("invalid_"))
    lines = [
        "# Symbol Data Coverage Report",
        "",
        f"- Generated: {generated_at}",
        f"- Data directory: `{data_dir}`",
        f"- Criteria: >= {required_months} fully covered UTC calendar months and "
        f">= {min_coverage * 100:.2f}% timestamp coverage. Split eligibility also requires "
        "complete frozen search, validation and holdout windows.",
        f"- Summary: {len(entries)} entries | ok={ok} | thin={thin} | missing={missing} | invalid={invalid}",
        "",
        "| Symbol | Status | Rows | First UTC | Last UTC | Coverage | Missing bars | Gaps | "
        "Fully covered months | Split-eligible | Reasons |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---|---|",
    ]
    for e in entries:
        rows = f"{e.unique_rows}/{e.rows}" if e.rows else "0"
        coverage = f"{e.coverage_pct:.2f}%" if e.rows else "n/a"
        months = f"{e.covered_months} ({', '.join(e.month_labels)})" if e.month_labels else "0"
        reasons = "; ".join(e.reasons) if e.reasons else "none"
        lines.append(
            f"| {e.symbol} | {e.status} | {rows} | {e.first_utc or 'n/a'} | "
            f"{e.last_utc or 'n/a'} | {coverage} | {e.missing_bars} | {e.gap_count} | "
            f"{months} | {'yes' if e.eligible_for_splits else 'no'} | {reasons} |")
    lines += [
        "",
        "Notes:",
        "- Missing/thin symbols are reported as-is; no OHLCV data is fabricated.",
        "- `coverage` counts unique timestamps on the configured base step between the first "
        "and last row. Historical gaps are shown separately from missing expected symbols.",
        "- This is a data-quality diagnostic, not a performance or edge claim.",
        "",
    ]
    return "\n".join(lines)


def render_csv(entries: list[SymbolCoverage]) -> str:
    columns = list(SymbolCoverage.__dataclass_fields__)
    rows = []
    for entry in entries:
        row = entry.as_dict()
        row["month_labels"] = "|".join(entry.month_labels)
        row["reasons"] = "|".join(entry.reasons)
        rows.append({key: row.get(key) for key in columns})
    return pd.DataFrame(rows, columns=columns).to_csv(index=False)
