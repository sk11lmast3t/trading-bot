"""Pytest coverage for thin-history/coverage diagnostics and report CLI."""
from __future__ import annotations

import os

import pandas as pd
import pytest

from core import data_coverage as C
from scripts import coverage_report as CLI


def _hourly_index(start="2026-01-01", end="2026-04-01 01:00"):
    # Frozen splits.month_windows treats a month as covered when the last bar
    # is within 5 minutes of month end; include 00:00 Apr 1 so March qualifies.
    return pd.date_range(start, end, freq="1h", inclusive="left")


def test_full_three_month_coverage_is_ok_and_eligible():
    idx = _hourly_index()
    entry = C.coverage_for_frame(idx, symbol="AAA/USDT", base_step="1h",
                                 required_months=3, min_coverage=0.98)
    assert entry.status == "ok" and not entry.eligible_for_splits
    assert entry.month_labels == ("2026-01", "2026-02", "2026-03")
    assert entry.coverage_pct == 100.0 and entry.missing_bars == 0 and entry.gap_count == 0
    assert entry.reasons == ("insufficient_frozen_split_windows",)


def test_gaps_duplicates_and_14_month_thinness_are_reported():
    idx = _hourly_index()
    gappy = idx.delete([10, 11, 12, 500])
    entry = C.coverage_for_frame(gappy, symbol="BBB/USDT", base_step="1h",
                                 required_months=14, min_coverage=0.999)
    assert entry.status == "thin" and not entry.eligible_for_splits
    assert entry.missing_bars == 4 and entry.gap_count >= 1
    assert any("only_2_of_14_fully_covered_months" in r for r in entry.reasons)
    assert any("coverage_" in r for r in entry.reasons)
    duplicate = C.coverage_for_frame(pd.concat([idx.to_series(), idx[:3].to_series()]),
                                     symbol="CCC/USDT", base_step="1h", required_months=3)
    assert duplicate.duplicates == 3 and duplicate.status == "thin"
    assert any(r.startswith("duplicate_timestamps:") for r in duplicate.reasons)


def test_scan_data_dir_and_missing_expected_symbols(tmp_path):
    idx = _hourly_index()
    frame = pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"),
                          "open": 1.0, "high": 1.1, "low": 0.9, "close": 1.05, "volume": 10.0})
    frame.to_csv(tmp_path / "AAA_USDT_5m.csv", index=False)
    entries = C.scan_data_dir(str(tmp_path), expected_symbols=["RIVER/USDT", "AAA_USDT"],
                              required_months=3, base_step="1h")
    by_symbol = {e.symbol: e for e in entries}
    assert set(by_symbol) == {"AAA/USDT", "RIVER/USDT"}
    assert by_symbol["AAA/USDT"].status == "ok"
    missing = by_symbol["RIVER/USDT"]
    assert missing.status == "missing_data" and missing.requires_access
    assert missing.reasons == ("not_present_in_local_data",)
    md = C.render_markdown(entries, data_dir=str(tmp_path), required_months=3,
                           min_coverage=0.98, generated_at="2026-12-25 00:00 UTC")
    assert "RIVER/USDT | missing_data" in md and "not_present_in_local_data" in md


def test_normalize_symbol_variants():
    assert C.normalize_symbol("RIVER/USDT") == "RIVER/USDT"
    assert C.normalize_symbol("river_usdt") == "RIVER/USDT"
    assert C.normalize_symbol("RIVER_USDT:USDT") == "RIVER/USDT"
    assert C.normalize_symbol("river") == "RIVER/USDT"
    assert C.symbol_from_filename("/x/RIVER_USDT_5m.csv") == "RIVER/USDT"


def test_cli_writes_report_and_refuses_overwrite(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    idx = _hourly_index()
    pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"), "open": 1.0,
                  "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}).to_csv(
        data / "AAA_USDT_5m.csv", index=False)
    out, csv = tmp_path / "report.md", tmp_path / "report.csv"
    argv = ["--data", str(data), "--base-step", "1h", "--required-months", "3",
            "--expect-symbols", "MISSING/USDT", "--out", str(out), "--csv", str(csv)]
    assert CLI.main(argv) == 0
    text = out.read_text(encoding="utf-8")
    assert "AAA/USDT | ok" in text and "MISSING/USDT | missing_data" in text
    table = pd.read_csv(csv)
    assert set(table["symbol"]) == {"AAA/USDT", "MISSING/USDT"}
    with pytest.raises(SystemExit):
        CLI.main(argv)
