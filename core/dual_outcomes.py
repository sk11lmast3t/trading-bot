"""Cost-complete causal outcome simulation for independent paper engines."""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace

import pandas as pd

from core.fills import exit_fee_rate, stop_fill, stop_reference_fill, tp_fill


@dataclass(frozen=True)
class OutcomeCosts:
    taker_fee: float = 0.0005
    slippage: float = 0.0003
    funding_rate_per_8h: float = 0.0

    def __post_init__(self):
        values = (self.taker_fee, self.slippage, self.funding_rate_per_8h)
        if any(isinstance(value, bool) or not math.isfinite(float(value)) for value in values):
            raise ValueError("outcome costs must be finite numbers")
        if self.taker_fee < 0 or not 0 <= self.slippage < 1:
            raise ValueError("invalid taker fee or slippage")

    @property
    def estimated_round_trip_bps(self):
        return 10000.0 * (2 * self.taker_fee + 2 * self.slippage +
                          abs(self.funding_rate_per_8h) / 16.0)


def simulate_linear_outcome(frame: pd.DataFrame, *, entry_index: int, side: str,
                            entry_price: float, stop_price: float, target_price: float,
                            costs: OutcomeCosts = OutcomeCosts(), max_hold_bars: int = 6,
                            bar_minutes: float = 5.0) -> dict:
    """Replay one market-entry linear position using the shared exit-fill rules.

    The signal bar is not reused as an outcome bar. Stop has priority over TP
    when OHLC touches both in one bar. If neither is reached, the position exits
    at the last available completed close up to the configured horizon. Caller
    must exclude truncated horizons before calling this function.
    """
    side = str(side).lower()
    if side not in {"long", "short"}:
        raise ValueError("side must be long or short")
    if isinstance(entry_index, bool) or not isinstance(entry_index, int) or entry_index < 0:
        raise ValueError("entry_index must be a non-negative integer")
    if isinstance(max_hold_bars, bool) or not isinstance(max_hold_bars, int) or max_hold_bars < 1:
        raise ValueError("max_hold_bars must be a positive integer")
    if not math.isfinite(float(bar_minutes)) or bar_minutes <= 0:
        raise ValueError("bar_minutes must be finite and positive")
    entry = float(entry_price)
    stop = float(stop_price)
    target = float(target_price)
    if not all(math.isfinite(value) and value > 0 for value in (entry, stop, target)):
        raise ValueError("entry, stop and target must be finite positive prices")
    if ((side == "long" and not stop < entry < target) or
            (side == "short" and not target < entry < stop)):
        raise ValueError("stop and target geometry does not match side")
    if entry_index + max_hold_bars >= len(frame):
        raise ValueError("outcome horizon is truncated by available bars")

    bt = SimpleNamespace(taker_fee=costs.taker_fee, maker_fee=costs.taker_fee,
                         tp_fee_role="taker")
    exit_reason, exit_reference, exit_fill, exit_index = None, None, None, None
    last_index = entry_index + max_hold_bars
    for index in range(entry_index + 1, last_index + 1):
        bar = frame.iloc[index]
        open_price = float(bar["open"])
        high = float(bar["high"])
        low = float(bar["low"])
        stop_hit = low <= stop if side == "long" else high >= stop
        target_price_fill = tp_fill(side, target, high, low)
        if stop_hit:
            exit_reference = stop_reference_fill(side, stop, open_price)
            exit_fill = stop_fill(side, stop, open_price, costs.slippage)
            exit_reason, exit_index = "SL", index
            break
        if target_price_fill is not None:
            exit_reference = target_price_fill
            exit_fill = target_price_fill
            exit_reason, exit_index = "TP", index
            break
    if exit_reason is None:
        exit_index = last_index
        exit_reference = float(frame.iloc[exit_index]["close"])
        exit_fill = stop_fill(side, exit_reference, exit_reference, costs.slippage)
        exit_reason = "TIME"

    hold_minutes = (exit_index - entry_index) * float(bar_minutes)
    signed_side = 1.0 if side == "long" else -1.0
    gross_pnl = signed_side * (exit_reference - entry)
    entry_fee = entry * costs.taker_fee
    entry_slippage = entry * costs.slippage
    exit_fee = exit_reference * exit_fee_rate(bt, exit_reason)
    exit_slippage = abs(exit_fill - exit_reference)
    funding_cost = (entry * costs.funding_rate_per_8h * hold_minutes / 480.0 *
                    signed_side)
    net_pnl = gross_pnl - entry_fee - entry_slippage - exit_fee - exit_slippage - funding_cost
    stop_risk = abs(entry - stop)
    return {
        "exit_reason": exit_reason,
        "exit_index": exit_index,
        "exit_reference_price": exit_reference,
        "exit_fill_price": exit_fill,
        "hold_minutes": hold_minutes,
        "gross_pnl_per_unit": gross_pnl,
        "entry_fee_per_unit": entry_fee,
        "entry_slippage_per_unit": entry_slippage,
        "exit_fee_per_unit": exit_fee,
        "exit_slippage_per_unit": exit_slippage,
        "funding_cost_per_unit": funding_cost,
        "net_pnl_per_unit": net_pnl,
        "net_return": net_pnl / entry,
        "net_r": net_pnl / stop_risk,
        "target_first": exit_reason == "TP",
        "stop_first": exit_reason == "SL",
        "time_expiry": exit_reason == "TIME",
        "net_profitable": net_pnl > 0,
    }
