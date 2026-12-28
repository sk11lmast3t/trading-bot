"""Offline regressions for Phase 4 accounting, coverage, causality and paths."""
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from core.data_coverage import coverage_for_file, coverage_for_frame
from core.fills import exit_fee_rate
from core.htf_context import compute_htf_context
from core.replay_accounting import mark_price_at
from core.risk_manager import RiskManager
from evolve.splits import discover_splits
from scripts import replay_paper_exits as replay
from scripts.fetch_trend_sr_history import ensure_isolated, output_file
from scripts import coverage_report


def frame(index):
    return pd.DataFrame(dict(open=100., high=101., low=99., close=100., volume=1.), index=index)


@pytest.mark.parametrize("side,stop,target,bar,reason,reference,exit_slip", [
    (1, 98., 105., (100., 101., 97., 100.), "STOP LOSS", 98., True),
    (-1, 102., 95., (100., 103., 99., 100.), "STOP LOSS", 102., True),
    (1, 98., 105., (96., 97., 95., 96.), "STOP LOSS", 96., True),
    (-1, 102., 95., (104., 105., 103., 104.), "STOP LOSS", 104., True),
    (1, 98., 105., (100., 106., 99., 105.), "TAKE PROFIT", 105., False),
    (-1, 102., 95., (100., 101., 94., 95.), "TAKE PROFIT", 95., False),
])
def test_paper_reference_accounting(side, stop, target, bar, reason, reference, exit_slip):
    cfg = replay.build_config(SimpleNamespace(capital=50., maker=.0002, taker=.0005,
        slippage=.0003, hold_minutes=525600., early_exit_r=0., stagnation_hours=0.,
        stagnation_band_r=.25))
    index = pd.date_range("2026-03-01 01:00", periods=4, freq="5min")
    data = frame(index)
    data.loc[index[2], ["open", "high", "low", "close"]] = bar
    result = replay.ExitReplayer(cfg).run_unit_trade("X/USDT", data, side, 100., stop, target, index[0])
    bt = cfg.backtest
    fees = 100. * bt.taker_fee + reference * exit_fee_rate(bt, reason)
    slip = 100. * bt.slippage + (reference * bt.slippage if exit_slip else 0.)
    expected = side * (reference - 100.) - fees - slip
    risk = abs(100. - stop) + RiskManager(cfg).stop_costs_per_unit(100., stop)
    assert result["reason"] == reason
    assert result["exit_price"] == pytest.approx(reference * (1 - side * bt.slippage) if exit_slip else reference)
    assert result["fees_unit"] == pytest.approx(fees)
    assert result["slippage_unit"] == pytest.approx(slip)
    assert result["pnl_unit"] == pytest.approx(expected)
    assert result["r"] == pytest.approx(expected / risk)


@pytest.mark.parametrize("missing", ["timestamp", "open", "high", "low", "close", "volume", "all_ohlcv"])
def test_required_history_columns(tmp_path, missing):
    data = frame(pd.date_range("2025-01-01", "2025-02-01", freq="5min", inclusive="left"))
    data.index.name = "timestamp"
    data = data.reset_index()
    data = data.drop(columns=(["open", "high", "low", "close", "volume"] if missing == "all_ohlcv" else [missing]))
    path = tmp_path / "X_USDT_5m.csv"
    data.to_csv(path, index=False)
    result = coverage_for_file(path, required_months=1)
    assert result.status == "invalid_history" and not result.eligible_for_splits


@pytest.mark.parametrize("column,value", [("open", "bad"), ("high", 99.), ("low", 101.),
                                         ("close", 0.), ("volume", -1.)])
def test_invalid_ohlcv_rejected(tmp_path, column, value):
    data = frame(pd.date_range("2025-01-01", periods=3, freq="5min"))
    data.index.name = "timestamp"
    if isinstance(value, str):
        data[column] = data[column].astype(object)
    data.iloc[1, data.columns.get_loc(column)] = value
    path = tmp_path / "X_USDT_5m.csv"
    data.to_csv(path)
    assert "invalid_ohlcv" in coverage_for_file(path).reasons


@pytest.mark.parametrize("removed,eligible", [
    ((), True), ((1,), False), ((10,), False), ((14,), False),
    ((1, 10), False), ((12,), True), ((12, 13), True),
])
def test_actual_frozen_split_windows(tmp_path, removed, eligible):
    # Sixteen calendar windows. Months 12 and 13 are unused by the frozen split.
    index = pd.date_range("2025-01-01", "2026-05-01", freq="1h")
    for month in removed:
        stamp = pd.Timestamp("2025-01-01") + pd.DateOffset(months=month, days=1)
        index = index.drop(stamp)
    data = frame(index)
    data.index.name = "timestamp"
    path = tmp_path / "X_USDT_5m.csv"
    data.to_csv(path)
    split = discover_splits(str(tmp_path))["X/USDT"]
    assert len(split.search) == 10 and len(split.validation) == len(split.holdout) == 2
    result = coverage_for_file(path, base_step="1h")
    assert result.eligible_for_splits is eligible
    if not eligible:
        assert any(r.startswith("incomplete_split_windows:") for r in result.reasons)
    else:
        assert not any(r.startswith("incomplete_split_windows:") for r in result.reasons)


def test_future_timestamps_do_not_change_context_or_marks():
    index = pd.date_range("2026-01-01", periods=12, freq="5min", tz="UTC")
    data = frame(index)
    asof = pd.Timestamp("2026-01-01 01:00", tz="UTC")
    baseline = compute_htf_context(data, asof, required=("1h",), min_bars=1)
    future = data.iloc[[-1]].set_axis(pd.DatetimeIndex([asof + pd.Timedelta("1min")]))
    extended = pd.concat([data, future, future])
    actual = compute_htf_context(extended, asof, required=("1h",), min_bars=1)
    assert baseline.valid and actual.valid and baseline.snapshot() == actual.snapshot()
    assert mark_price_at(data, asof) == mark_price_at(extended, asof) == 100.
    duplicate = pd.concat([data, data.iloc[[-1]]])
    assert "duplicate_timestamps" in compute_htf_context(duplicate, asof, required=("1h",), min_bars=1).reasons
    assert mark_price_at(duplicate, asof) is None
    assert mark_price_at(data, asof + pd.Timedelta("5min")) is None


def test_historical_offgrid_and_nat_still_fail_closed():
    index = pd.date_range("2026-01-01", periods=12, freq="5min")
    data = frame(index)
    bad = data.iloc[[-1]].set_axis(pd.DatetimeIndex(["2026-01-01 00:51"]))
    assert not compute_htf_context(pd.concat([data, bad]), "2026-01-01 01:00",
                                   required=("1h",), min_bars=1).valid
    bad.index = pd.DatetimeIndex([pd.NaT])
    assert not compute_htf_context(pd.concat([data, bad]), "2026-01-01 01:00",
                                   required=("1h",), min_bars=1).valid
    assert mark_price_at(pd.concat([data, bad]), "2026-01-01 01:00") is None


@pytest.mark.parametrize("part", ["", "core", "config", "scripts", "reports", "data/paper_sessions", "models"])
def test_repository_destinations_rejected(part):
    with pytest.raises(SystemExit):
        ensure_isolated(str(Path(replay.REPO) / part))


@pytest.mark.parametrize("label", ["../escape", "..", "a/b", r"a\b", "/absolute", r"C:\absolute", "C:relative", "", "."])
def test_unsafe_labels_rejected(tmp_path, label):
    with pytest.raises(ValueError):
        replay.output_path(str(tmp_path), label, "_trades.csv")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("path", [r"\\server\share\folder", "//server/share/folder", "C:relative"])
def test_network_and_drive_relative_paths_rejected_without_io(path):
    with pytest.raises(SystemExit):
        ensure_isolated(path)


def test_external_path_no_overwrite_and_preflight(tmp_path):
    assert Path(ensure_isolated(str(tmp_path))) == tmp_path.resolve()
    replay.write_outputs(str(tmp_path), "run", [], {})
    original = (tmp_path / "run_trades.csv").read_bytes()
    with pytest.raises(SystemExit):
        replay.write_outputs(str(tmp_path), "run", [], {})
    assert (tmp_path / "run_trades.csv").read_bytes() == original
    (tmp_path / "next_random_runs.csv").write_text("existing", encoding="utf8")
    with pytest.raises(SystemExit):
        replay._replay(SimpleNamespace(out=str(tmp_path), label="next", mode="all"))
    assert not (tmp_path / "next_model_trades.csv").exists()


def test_symlink_into_repository_is_rejected(tmp_path):
    link = tmp_path / "link"
    try:
        link.symlink_to(replay.REPO, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    with pytest.raises(SystemExit):
        ensure_isolated(str(link / "core"))


def test_fetch_rejects_output_symlink_escape(tmp_path):
    link = tmp_path / "X_USDT_5m.csv"
    try:
        link.symlink_to(Path(replay.REPO) / "README.md")
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    with pytest.raises(SystemExit):
        output_file(str(tmp_path), "X/USDT")


def test_invalid_history_cli_reports_failure(tmp_path, capsys):
    pd.DataFrame({"timestamp": ["2025-01-01"]}).to_csv(tmp_path / "X_USDT_5m.csv", index=False)
    assert coverage_report.main(["--data", str(tmp_path)]) == 2
    assert "invalid_history" in capsys.readouterr().out


def test_five_minute_gap_inside_frozen_window():
    index = pd.date_range("2025-01-01", "2026-04-01", freq="5min", inclusive="left").delete(1)
    result = coverage_for_frame(index)
    assert result.coverage_pct > 99.99 and not result.eligible_for_splits
    assert "incomplete_split_windows:2025-01" in result.reasons


def test_file_must_be_readable_by_frozen_splitter(tmp_path):
    index = pd.date_range("2025-01-01", "2026-03-01", freq="1h")
    data = frame(index)
    data.index.name = "timestamp"
    data = data.reset_index()
    data["timestamp"] = data["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    data.loc[1, "timestamp"] = data.loc[1, "timestamp"].replace(" ", "T")
    path = tmp_path / "X_USDT_5m.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError):
        discover_splits(str(tmp_path))
    result = coverage_for_file(path, base_step="1h")
    assert not result.eligible_for_splits and "split_timestamp_parse_error" in result.reasons
