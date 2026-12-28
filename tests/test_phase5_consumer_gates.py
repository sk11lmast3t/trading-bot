"""Offline tests for the research entry-point boundary."""
from types import SimpleNamespace

import pandas as pd
import pytest

from core.research_data import (
    complete_samples, partition_for_window, require_eligible_file, require_grid_window,
    validated_splits,
)
from evolve import evaluate, propose
from scripts import (
    generate_baseline_report, parity_replay, replay_paper_exits,
    research_trend_sr_leverage, research_trend_sr_prob, train_trend_sr_prob,
)


@pytest.fixture
def invalid_history(tmp_path):
    path = tmp_path / "X_USDT_5m.csv"
    path.write_text("timestamp,open,high,low,close,volume\n"
                    "2023-01-01 00:00,1,2,1,2,5\n"
                    "not-a-timestamp,1,2,1,2,5\n", encoding="utf-8")
    return tmp_path, path


@pytest.mark.parametrize("kind", ["missing_columns", "invalid_time", "short"])
def test_invalid_history_fails_closed(tmp_path, kind):
    path = tmp_path / "X_USDT_5m.csv"
    content = {
        "missing_columns": "timestamp,close\n2023-01-01,1\n",
        "invalid_time": "timestamp,open,high,low,close,volume\nbad,1,2,1,2,5\n",
        "short": "timestamp,open,high,low,close,volume\n2023-01-01,1,2,1,2,5\n",
    }[kind]
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="Ineligible research history"):
        require_eligible_file(path)


@pytest.mark.parametrize("workflow", ["train", "prob", "leverage", "replay_train",
                                      "replay", "evolve", "propose", "baseline", "parity"])
def test_entrypoints_reject_before_research(invalid_history, monkeypatch, workflow):
    directory, path = invalid_history
    def forbidden(*args, **kwargs):
        pytest.fail("research reached before coverage validation")
    for module in (train_trend_sr_prob, research_trend_sr_prob,
                   research_trend_sr_leverage, replay_paper_exits):
        monkeypatch.setattr(module, "generate_samples", forbidden)
    monkeypatch.setattr(replay_paper_exits, "collect_samples", forbidden)
    monkeypatch.setattr(replay_paper_exits, "load_model", forbidden)
    monkeypatch.setattr(evaluate, "candidate_path", forbidden)
    monkeypatch.setattr(generate_baseline_report, "make_cfg", forbidden)
    monkeypatch.setattr(parity_replay, "run_bot", forbidden)
    out = str(directory / "new-output")
    data = str(directory)
    with pytest.raises(ValueError, match="Ineligible research history"):
        if workflow == "train":
            train_trend_sr_prob.main(["--data", data, "--out", out])
        elif workflow == "prob":
            research_trend_sr_prob.main(["--data", data])
        elif workflow == "leverage":
            research_trend_sr_leverage.walk_forward(data, [], 4, None, None)
        elif workflow == "replay_train":
            args = replay_paper_exits.parser().parse_args(
                ["train", "--data", data, "--symbols", "X/USDT", "--train-start",
                 "2023-01-01", "--train-end", "2023-02-01", "--out", out])
            replay_paper_exits.cmd_train(args)
        elif workflow == "replay":
            args = replay_paper_exits.parser().parse_args(
                ["replay", "--data", data, "--symbols", "X/USDT", "--start",
                 "2023-01-01", "--end", "2023-02-01", "--out", out, "--model", out])
            replay_paper_exits._replay(args)
        elif workflow == "evolve":
            evaluate.evaluate_candidate("unused", data_dir=data)
        elif workflow == "propose":
            propose._search_months(data)
        elif workflow == "baseline":
            generate_baseline_report.run_task((str(path), "X/USDT", "unused", "x", "x", {}))
        else:
            monkeypatch.setattr("sys.argv", ["parity", "--csv", str(path), "--symbol",
                                "X/USDT", "--start", "2023-01-01", "--end", "2023-02-01"])
            parity_replay.main_cli()


@pytest.fixture(scope="module")
def complete_history(tmp_path_factory):
    directory = tmp_path_factory.mktemp("complete-history")
    idx = pd.date_range("2023-01-01", "2024-03-01", freq="5min", inclusive="left")
    frame = pd.DataFrame({"open": 100., "high": 101., "low": 99.,
                          "close": 100., "volume": 1.}, index=idx)
    frame.index.name = "timestamp"
    frame.to_csv(directory / "X_USDT_5m.csv")
    return directory, frame


def test_frozen_windows_and_missing_candle(complete_history, tmp_path):
    directory, frame = complete_history
    splits = validated_splits(directory, aligned=True)
    split = splits["X/USDT"]
    assert partition_for_window(split, "2023-01-01", "2023-02-01", search_only=True) == "search"
    with pytest.raises(ValueError, match="one frozen"):
        partition_for_window(split, "2023-10-01", "2023-12-01", search_only=True)
    broken = tmp_path / "X_USDT_5m.csv"
    frame.drop(frame.index[100]).to_csv(broken)
    with pytest.raises(ValueError, match="incomplete_split_windows"):
        validated_splits(tmp_path)
    with pytest.raises(ValueError, match="Incomplete candles"):
        require_grid_window(frame.drop(frame.index[100]).index, "2023-01-01", "2023-02-01")


def test_truncated_labels_excluded():
    params = SimpleNamespace(max_hold_bars_5m=10, runner_hold_bars_5m=20)
    samples = [{"decision_time": pd.Timestamp("2023-01-01")},
               {"decision_time": pd.Timestamp("2023-01-01 01:00")}]
    assert complete_samples(samples, "2023-01-01 02:00", params) == samples[:1]

def test_partition_reader_stays_out_of_holdout(complete_history):
    from evolve.splits import discover_splits, load_partition
    directory, _ = complete_history
    split = discover_splits(str(directory))["X/USDT"]
    search = load_partition(split, "search", warmup_bars=0)
    validation = load_partition(split, "validation", warmup_bars=0)
    assert search.index[0] == split.search[0][0]
    assert search.index[-1] < split.search[-1][1]
    assert validation.index[0] == split.validation[0][0]
    assert validation.index[-1] < split.holdout[0][0]


def test_requested_missing_symbol_is_not_silently_omitted():
    from core.research_data import select_splits
    with pytest.raises(ValueError, match="Missing requested"):
        select_splits({"X/USDT": object()}, ["X/USDT", "Y/USDT"])
