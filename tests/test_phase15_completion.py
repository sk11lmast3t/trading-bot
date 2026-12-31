from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from core.research_provenance import research_identity
from core.trend_sr_prob import Costs, Params, run_portfolio
from evolve.ledger import append_entry, reserve_holdout


def test_open_loss_halts_new_portfolio_entries():
    t = pd.Timestamp("2026-01-01")
    frames = {"X": pd.DataFrame({"close": [70.0]}, index=[t])}
    first = dict(symbol="X", side=1, entry_time=t, exit_time_fixed=t + pd.Timedelta(hours=2),
                 entry_open=100.0, ret_fixed=-0.3, p=0.9, ev=1, align1=1, stop_frac=0.02)
    second = dict(first, symbol="Y", entry_time=t + pd.Timedelta(minutes=5))
    params = replace(Params(), drawdown_halt=0.05, notional_cap=0.4)
    result = run_portfolio([first, second], "fixed", params, Costs(0, 0), mark_frames=frames)
    assert len(result["trades"]) == 1
    assert result["halted"]
    assert result["skips"]["drawdown_halt"] == 1


def test_missing_open_mark_blocks_new_entry():
    t = pd.Timestamp("2026-01-01")
    a = dict(symbol="X", side=1, entry_time=t, exit_time_fixed=t + pd.Timedelta(hours=2),
             entry_open=100.0, ret_fixed=0.1, p=0.9, ev=1, align1=1, stop_frac=0.02)
    b = dict(a, symbol="Y", entry_time=t + pd.Timedelta(minutes=5))
    result = run_portfolio([a, b], "fixed", costs=Costs(0, 0))
    assert len(result["trades"]) == 1
    assert result["skips"]["unpriced_open_position"] == 1


def test_recovered_open_loss_still_latches_halt():
    t = pd.Timestamp("2026-01-01")
    frame = pd.DataFrame({"close": [70.0, 100.0, 100.0]},
                         index=pd.date_range(t, periods=3, freq="5min"))
    a = dict(symbol="X", side=1, entry_time=t, exit_time_fixed=t + pd.Timedelta(hours=2),
             entry_open=100.0, ret_fixed=0, p=0.9, ev=1, align1=1, stop_frac=0.02)
    b = dict(a, symbol="Y", entry_time=t + pd.Timedelta(minutes=15))
    result = run_portfolio([a, b], "fixed", replace(Params(), drawdown_halt=0.05),
                           Costs(0, 0), mark_frames={"X": frame})
    assert len(result["trades"]) == 1
    assert result["skips"]["drawdown_halt"] == 1


def test_holdout_reservation_is_single_attempt(tmp_path):
    path = tmp_path / "ledger.jsonl"
    candidate = append_entry(dict(event="candidate", name="example"), path)
    def reserve(_):
        try:
            reserve_holdout("example", dict(event="holdout_attempt", name="example"), candidate, path)
            return True
        except RuntimeError:
            return False
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(reserve, range(4))) == 1


def test_research_identity_requires_snapshot(tmp_path):
    class Split:
        snapshot = None
    source = tmp_path / "source.py"
    source.write_text("x = 1", encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot"):
        research_identity({"X": Split()}, Params(), Costs(), [source], seed=None, window=())
