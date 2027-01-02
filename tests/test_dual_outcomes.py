import pandas as pd
import pytest

from core.dual_outcomes import OutcomeCosts, simulate_linear_outcome


def _bars(rows):
    index = pd.date_range("2026-01-01", periods=len(rows), freq="5min")
    return pd.DataFrame(rows, columns=("open", "high", "low", "close"), index=index)


def test_long_target_outcome_costs_each_side_once_and_uses_shared_tp_fill():
    frame = _bars([
        (100, 100, 100, 100),
        (100, 103, 99, 102),
        *[(102, 102, 101, 101.5)] * 5,
        (101, 101, 101, 101),
    ])
    costs = OutcomeCosts(taker_fee=0.001, slippage=0.002, funding_rate_per_8h=0.008)
    result = simulate_linear_outcome(
        frame, entry_index=0, side="long", entry_price=100,
        stop_price=95, target_price=102, costs=costs, max_hold_bars=6)
    assert result["exit_reason"] == "TP"
    assert result["gross_pnl_per_unit"] == pytest.approx(2)
    assert result["entry_fee_per_unit"] == pytest.approx(0.1)
    assert result["entry_slippage_per_unit"] == pytest.approx(0.2)
    assert result["exit_fee_per_unit"] == pytest.approx(0.102)
    assert result["exit_slippage_per_unit"] == 0
    assert result["funding_cost_per_unit"] == pytest.approx(100 * 0.008 * 5 / 480)
    expected_net = 2 - 0.1 - 0.2 - 0.102 - 100 * 0.008 * 5 / 480
    assert result["net_pnl_per_unit"] == pytest.approx(expected_net)
    assert result["net_return"] == pytest.approx(expected_net / 100)
    assert result["target_first"] and result["net_profitable"]


def test_short_stop_outcome_uses_adverse_gap_and_short_funding_sign():
    frame = _bars([
        (100, 100, 100, 100),
        (100, 106, 99, 105),
        *[(105, 106, 104, 105)] * 5,
        (105, 105, 105, 105),
    ])
    result = simulate_linear_outcome(
        frame, entry_index=0, side="short", entry_price=100,
        stop_price=105, target_price=90,
        costs=OutcomeCosts(taker_fee=0.001, slippage=0.01,
                           funding_rate_per_8h=0.008), max_hold_bars=6)
    assert result["exit_reason"] == "SL"
    assert result["exit_reference_price"] == 105
    assert result["exit_fill_price"] == pytest.approx(106.05)
    assert result["gross_pnl_per_unit"] == -5
    assert result["funding_cost_per_unit"] < 0  # positive funding is received by a short
    assert result["stop_first"] and not result["target_first"]
    assert result["net_pnl_per_unit"] < result["gross_pnl_per_unit"]


def test_same_bar_stop_and_target_uses_adverse_first_policy():
    frame = _bars([
        (100, 100, 100, 100),
        (100, 106, 94, 100),
        *[(100, 100, 100, 100)] * 5,
        (100, 100, 100, 100),
    ])
    result = simulate_linear_outcome(
        frame, entry_index=0, side="long", entry_price=100,
        stop_price=95, target_price=105, costs=OutcomeCosts(), max_hold_bars=6)
    assert result["exit_reason"] == "SL"
    assert result["stop_first"] is True
    assert result["target_first"] is False


def test_time_expiry_is_distinct_from_target_first_and_stop_first():
    frame = _bars([
        (100, 100, 100, 100),
        *[(100, 101, 99, 100.5)] * 6,
        (100.5, 100.5, 100.5, 100.5),
    ])
    result = simulate_linear_outcome(
        frame, entry_index=0, side="long", entry_price=100,
        stop_price=95, target_price=105,
        costs=OutcomeCosts(taker_fee=0, slippage=0, funding_rate_per_8h=0),
        max_hold_bars=6)
    assert result["exit_reason"] == "TIME"
    assert result["time_expiry"] is True
    assert result["target_first"] is False
    assert result["stop_first"] is False
    assert result["net_profitable"] is True


def test_truncated_horizon_is_rejected_instead_of_fabricating_expiry():
    frame = _bars([(100, 100, 100, 100)] * 6)
    with pytest.raises(ValueError, match="truncated"):
        simulate_linear_outcome(
            frame, entry_index=0, side="long", entry_price=100,
            stop_price=95, target_price=105, max_hold_bars=6)


def test_builder_keeps_engine_identity_partition_and_causal_feature_rows(monkeypatch):
    from evolve.splits import DataSplit
    from core.dual_probability import ENGINE_FEATURES
    from core.strategies import Signal, TradeSetup
    import scripts.build_dual_engine_outcomes as builder

    index = pd.date_range("2025-01-01", periods=1450, freq="5min")
    frame = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0,
                          "close": 100.0, "volume": 10.0}, index=index)
    frame.iloc[1441, frame.columns.get_loc("high")] = 106.0
    frame.iloc[1441, frame.columns.get_loc("close")] = 105.5
    csv = frame.rename_axis("timestamp").to_csv().encode()
    start, end = index[1440], index[-1] + pd.Timedelta(minutes=5)
    split = DataSplit("BTC/USDT", "memory.csv", ((start, end),),
                      ((start, end),), ((end, end + pd.Timedelta(days=1)),), csv)
    monkeypatch.setattr(builder, "validated_splits", lambda *a, **k: {"BTC/USDT": split})

    class FakeStrategy:
        lookback_bars = 1440
        name = ""

        def __init__(self, config):
            assert config.mode == "paper"
            self.calls = 0

        def analyze_for_symbol(self, window, symbol):
            self.calls += 1
            if self.calls != 1:
                return TradeSetup(Signal.HOLD, strategy_name=self.name)
            features = {name: 0.25 for name in ENGINE_FEATURES[self.name]
                        if name != "estimated_cost_bps"}
            return TradeSetup(
                Signal.LONG, 100.0, 95.0, 105.0, 0.50, self.name,
                metadata={"engine": self.name, "direction": "LONG",
                          "trend_4h": 1,
                          "forecast_feature_time": window.index[-1].isoformat(),
                          "forecast_features": features,
                          "setup_zone_id": self.name + ":zone"})

    monkeypatch.setattr(builder, "ENGINE_TYPES", {
        "liquidity_sweep_reversal": type(
            "FakeSweep", (FakeStrategy,), {"name": "liquidity_sweep_reversal"}),
        "breakout_retest_continuation": type(
            "FakeBreakout", (FakeStrategy,), {"name": "breakout_retest_continuation"}),
    })
    rows, hashes = builder.build_rows("unused", partition="search", symbols=["BTC/USDT"])
    assert len(rows) == 2
    assert {row["engine"] for row in rows} == set(builder.ENGINE_TYPES)
    assert all(row["direction"] == "LONG" and row["partition"] == "search" for row in rows)
    assert all(row["target_first"] and row["net_profitable"] for row in rows)
    assert all(pd.Timestamp(row["feature_time"]) <= pd.Timestamp(row["entry_time"])
               for row in rows)
    assert len({row["trade_id"] for row in rows}) == 2
    assert hashes["BTC/USDT"]
    assert all(row["features"]["estimated_cost_bps"] == pytest.approx(16.0)
               for row in rows)


def test_builder_rejects_holdout_before_reading_data():
    from scripts.build_dual_engine_outcomes import build_rows
    with pytest.raises(ValueError, match="HOLDOUT is unavailable"):
        build_rows("does-not-exist", partition="holdout")
