"""Pure accounting helpers for realistic offline trade replay (research only).

Nothing in this module reads files, calls the network or touches the live bot.
All functions are deterministic and validate their inputs strictly.

Conventions
-----------
* ``side`` is ``+1`` for long and ``-1`` for short.
* ``funding_cost`` is positive when the trader PAYS and negative when the
  trader RECEIVES. In ``signed`` mode a long pays a positive funding rate and
  a short receives it; a negative rate reverses that. ``cost`` mode matches
  the paper engine's conservative ``abs(rate)`` charge on both sides.
* Funding is time-prorated over the 8-hour funding period, matching the live
  paper engine's proportional estimate (``hold_minutes / 480``). It is not a
  model of exact funding-timestamp settlements.
* Liquidation uses a simplified isolated-margin distance
  margin equity against maintenance and estimated closing costs at the mark.
  A gap through the
  liquidation level fills at the bar open (worse than the liquidation level);
  an intrabar breach fills at the liquidation level. Losses are capped at the
  posted isolated margin.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping

import pandas as pd

FUNDING_MODES = ("signed", "cost", "none")
FUNDING_PERIOD_MINUTES = 480.0


@dataclass(frozen=True)
class ReplayAccountingConfig:
    """Opt-in replay accounting settings (all legacy defaults stay inert)."""
    use_unrealized_equity: bool = False
    simulate_liquidation: bool = False
    funding_rate: float = 0.0
    funding_mode: str = "signed"
    maintenance_rate: float = 0.01
    liquidation_fee_rate: float = 0.0
    liquidation_buffer: float = 0.003

    def __post_init__(self):
        _number(self.funding_rate, "funding_rate")
        _number(self.maintenance_rate, "maintenance_rate", nonnegative=True)
        if self.funding_mode not in FUNDING_MODES:
            raise ValueError(f"funding_mode must be one of {FUNDING_MODES}, got {self.funding_mode!r}")
        if self.maintenance_rate >= 1.0:
            raise ValueError("maintenance_rate must be < 1")
        for name in ("liquidation_fee_rate", "liquidation_buffer"):
            if _number(getattr(self, name), name, nonnegative=True) >= 1:
                raise ValueError(f"{name} must be < 1")

    @property
    def active(self) -> bool:
        return bool(self.use_unrealized_equity or self.simulate_liquidation
                    or (self.funding_rate != 0.0 and self.funding_mode != "none"))


def _number(value, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and out <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if nonnegative and out < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return out


def _side(value) -> int:
    if isinstance(value, bool) or value not in (-1, 1):
        raise ValueError(f"side must be +1 or -1, got {value!r}")
    return int(value)


def _ts(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError("timestamp is missing or invalid")
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.as_unit("ns")


def liquidation_distance(leverage: float, maintenance_rate: float = 0.01, *,
                         side: int = 1, entry_cost_rate: float = 0.0,
                         exit_cost_rate: float = 0.0, liquidation_fee_rate: float = 0.0,
                         funding_cost_rate: float = 0.0) -> float:
    """Fractional adverse move to the isolated-margin boundary."""
    lev = _number(leverage, "leverage", positive=True)
    mm = _number(maintenance_rate, "maintenance_rate", nonnegative=True)
    s = _side(side)
    ec = _number(entry_cost_rate, "entry_cost_rate", nonnegative=True)
    xc = _number(exit_cost_rate, "exit_cost_rate", nonnegative=True)
    lc = _number(liquidation_fee_rate, "liquidation_fee_rate", nonnegative=True)
    fc = _number(funding_cost_rate, "funding_cost_rate")
    m = mm + xc + lc
    if m >= 1 or 1 / lev - ec - fc <= m:
        raise ValueError("no safe liquidation distance")
    return (1 / lev - ec - fc - m) / (1 - s * m)


def liquidation_price(entry_price: float, side: int, leverage: float,
                      maintenance_rate: float = 0.01, *, entry_cost_rate: float = 0.0,
                      exit_cost_rate: float = 0.0, liquidation_fee_rate: float = 0.0,
                      funding_cost_rate: float = 0.0) -> float:
    """Solve isolated equity at mark = maintenance plus closing costs at mark.

    Entry costs and signed accrued funding are fractions of entry notional.
    Closing costs and maintenance are fractions of mark notional.
    """
    entry = _number(entry_price, "entry_price", positive=True)
    s = _side(side)
    distance = liquidation_distance(leverage, maintenance_rate, side=s,
                                    entry_cost_rate=entry_cost_rate, exit_cost_rate=exit_cost_rate,
                                    liquidation_fee_rate=liquidation_fee_rate,
                                    funding_cost_rate=funding_cost_rate)
    price = entry * (1 - s * distance)
    if price <= 0.0:
        raise ValueError("non-positive liquidation price")
    return price


def constrain_liquidation_plan(plan, *, entry, stop, side, maintenance_rate,
                               entry_cost_rate, exit_cost_rate, liquidation_fee_rate,
                               funding_reserve_rate, buffer):
    """Cap leverage so the buffered stop precedes the same liquidation boundary.

    The risk-based notional is unchanged. Only its required margin increases.
    Funding reserve is the worst payable fraction over the maximum hold.
    """
    s = _side(side)
    entry = _number(entry, "entry", positive=True)
    stop = _number(stop, "stop", positive=True)
    mm = _number(maintenance_rate, "maintenance_rate", nonnegative=True)
    ec = _number(entry_cost_rate, "entry_cost_rate", nonnegative=True)
    xc = _number(exit_cost_rate, "exit_cost_rate", nonnegative=True)
    lc = _number(liquidation_fee_rate, "liquidation_fee_rate", nonnegative=True)
    fr = _number(funding_reserve_rate, "funding_reserve_rate", nonnegative=True)
    buf = _number(buffer, "buffer", nonnegative=True)
    stop_distance = s * (entry - stop) / entry
    m = mm + xc + lc
    if stop_distance <= 0 or m >= 1 or buf >= 1:
        return {"allowed": False, "reason": "liquidation_distance"}
    required_inverse = ec + fr + m + (stop_distance + buf) * (1 - s * m)
    lev = min(_number(plan["leverage"], "leverage", positive=True), 1 / required_inverse)
    # Keep a strict separation even at floating-point equality.
    lev = math.nextafter(lev, 0.0)
    if lev < 1:
        return {"allowed": False, "reason": "liquidation_distance"}
    try:
        boundary = liquidation_price(entry, s, lev, mm, entry_cost_rate=ec,
                                     exit_cost_rate=xc, liquidation_fee_rate=lc,
                                     funding_cost_rate=fr)
    except ValueError:
        return {"allowed": False, "reason": "liquidation_distance"}
    notional = _number(plan["notional"], "notional", positive=True)
    return {**plan, "leverage": lev, "margin": notional / lev,
            "liquidation_price": boundary}


def liquidation_breach(bar_open: float, bar_high: float, bar_low: float, side: int,
                       liq_price: float) -> tuple[bool, float | None, str]:
    """Return ``(breached, fill_price, kind)`` for one completed OHLC bar.

    Gap-through-open takes precedence and fills at the open; an intrabar
    breach fills at the liquidation level. No inference is made about the
    intrabar path order inside the bar.
    """
    o = _number(bar_open, "bar_open", positive=True)
    h = _number(bar_high, "bar_high", positive=True)
    l = _number(bar_low, "bar_low", positive=True)
    liq = _number(liq_price, "liq_price", positive=True)
    s = _side(side)
    if s == 1:
        if o <= liq:
            return True, o, "gap_open"
        if l <= liq:
            return True, liq, "intrabar"
        return False, None, ""
    if o >= liq:
        return True, o, "gap_open"
    if h >= liq:
        return True, liq, "intrabar"
    return False, None, ""


def funding_cost(side: int, notional: float, funding_rate: float, hold_minutes: float,
                 mode: str = "signed", period_minutes: float = FUNDING_PERIOD_MINUTES) -> float:
    """Funding paid (positive) or received (negative) over ``hold_minutes``."""
    s = _side(side)
    n = _number(notional, "notional", nonnegative=True)
    rate = _number(funding_rate, "funding_rate")
    minutes = _number(hold_minutes, "hold_minutes", nonnegative=True)
    period = _number(period_minutes, "period_minutes", positive=True)
    if mode not in FUNDING_MODES:
        raise ValueError(f"funding mode must be one of {FUNDING_MODES}, got {mode!r}")
    if mode == "none" or n == 0.0 or minutes == 0.0:
        return 0.0
    magnitude = n * rate * minutes / period
    if mode == "cost":
        return abs(magnitude)
    return s * magnitude


def unrealized_pnl(entry_price: float, quantity: float, side: int, mark_price: float) -> float:
    """Mark-to-market price PnL (fees/funding excluded)."""
    entry = _number(entry_price, "entry_price", positive=True)
    qty = _number(quantity, "quantity", nonnegative=True)
    mark = _number(mark_price, "mark_price", positive=True)
    return (mark - entry) * qty * _side(side)


@dataclass(frozen=True)
class OpenPosition:
    symbol: str
    side: int
    entry_price: float
    quantity: float
    leverage: float
    margin: float
    margin_rate: float = 0.0
    entry_time: pd.Timestamp | None = None
    entry_fee: float = 0.0
    entry_slippage: float = 0.0

    def __post_init__(self):
        _side(self.side)
        _number(self.entry_price, "entry_price", positive=True)
        _number(self.quantity, "quantity", nonnegative=True)
        _number(self.leverage, "leverage", positive=True)
        _number(self.margin, "margin", nonnegative=True)
        _number(self.margin_rate, "margin_rate", nonnegative=True)
        _number(self.entry_fee, "entry_fee", nonnegative=True)
        _number(self.entry_slippage, "entry_slippage", nonnegative=True)
        if not isinstance(self.symbol, str) or not self.symbol:
            raise ValueError("symbol must be a non-empty string")
        if self.entry_time is not None:
            object.__setattr__(self, "entry_time", _ts(self.entry_time))

    @property
    def entry_notional(self) -> float:
        return self.entry_price * self.quantity


@dataclass(frozen=True)
class AccountSnapshot:
    realized_balance: float
    unrealized_pnl: float
    accrued_funding: float
    entry_costs: float
    equity: float
    used_margin: float
    available_margin: float
    gross_exposure: float
    unpriced_symbols: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "realized_balance": self.realized_balance,
            "unrealized_pnl": self.unrealized_pnl,
            "accrued_funding": self.accrued_funding,
            "entry_costs": self.entry_costs,
            "equity": self.equity,
            "used_margin": self.used_margin,
            "available_margin": self.available_margin,
            "gross_exposure": self.gross_exposure,
            "unpriced_symbols": list(self.unpriced_symbols),
        }


def mark_price_at(frame: pd.DataFrame, asof, *, bar_step: str | pd.Timedelta = "5min") -> float | None:
    """Latest completed-bar close at or before ``asof`` (no lookahead).

    Candle timestamps are bar OPEN times, so only bars opening at or before
    ``asof - bar_step`` are completed. Stale/missing/malformed closes return
    ``None`` instead of raising or fabricating a price.
    """
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    if "close" not in frame.columns or not isinstance(frame.index, pd.DatetimeIndex):
        return None
    ts = _ts(asof)
    step = pd.Timedelta(bar_step)
    if step <= pd.Timedelta(0):
        raise ValueError("bar_step must be positive")
    idx = frame.index
    if idx.hasnans:
        return None  # An unplaceable timestamp cannot be safely classified.
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    idx = idx.as_unit("ns")
    cutoff = ts - step
    if idx.is_monotonic_increasing and idx.is_unique:
        position = int(idx.searchsorted(cutoff, side="right")) - 1
        if position < 0 or cutoff - idx[position] >= step:
            return None
        try:
            value = float(frame["close"].iloc[position])
        except (TypeError, ValueError, IndexError):
            return None
        return value if math.isfinite(value) and value > 0 else None
    mask = idx <= cutoff
    if not bool(mask.any()):
        return None
    eligible = idx[mask]
    if eligible.has_duplicates or cutoff - eligible.max() >= step:
        return None
    # Only the observable subset participates in duplicate validation and lookup.
    position = int(eligible.get_indexer([eligible.max()])[0])
    if position < 0:
        return None
    try:
        value = float(frame.loc[mask, "close"].iloc[position])
    except (TypeError, ValueError, IndexError):
        return None
    if not math.isfinite(value) or value <= 0.0:
        return None
    return value


def risk_observation_times(frames, positions, start, end):
    """Completed 5m closes and exits while positions are open, plus end.

    Positions contains (symbol, exit_time) pairs. No future prices are read.
    """
    start, end = _ts(start), _ts(end)
    times = {end}
    step = pd.Timedelta("5min")
    for symbol, exit_time in positions:
        exit_time = _ts(exit_time)
        if start < exit_time <= end:
            times.add(exit_time)
        frame = frames.get(symbol)
        if frame is None or not isinstance(frame.index, pd.DatetimeIndex):
            continue
        index = frame.index
        if index.tz is not None:
            index = index.tz_convert("UTC").tz_localize(None)
        if not index.is_monotonic_increasing:
            continue
        lo = index.searchsorted(start - step, side="right")
        hi = index.searchsorted(min(end, exit_time) - step, side="right")
        times.update(index[lo:hi] + step)
    return sorted(times)


def account_snapshot(realized_balance: float,
                     positions: Iterable[OpenPosition],
                     marks: Mapping[str, float | None], *,
                     funding_rate: float = 0.0,
                     funding_mode: str = "signed",
                     funding_period_minutes: float = FUNDING_PERIOD_MINUTES,
                     asof=None,
                     include_entry_costs: bool = True) -> AccountSnapshot:
    """Mark open positions to market and compute margin/exposure totals.

    ``realized_balance`` is cash from closed trades only. When
    ``include_entry_costs`` is true, open positions' entry fees and slippage
    are deducted from equity as an incurred cost; funding is accrued from each
    position's ``entry_time`` to ``asof``. Positions with no usable mark are
    listed in ``unpriced_symbols`` and conservatively contribute zero price
    PnL; callers that must fail closed should check that tuple.
    """
    balance = _number(realized_balance, "realized_balance")
    rate = _number(funding_rate, "funding_rate")
    period = _number(funding_period_minutes, "funding_period_minutes", positive=True)
    if funding_mode not in FUNDING_MODES:
        raise ValueError(f"funding mode must be one of {FUNDING_MODES}, got {funding_mode!r}")
    asof_ts = None if asof is None else _ts(asof)

    unrealized = 0.0
    accrued_funding = 0.0
    entry_costs = 0.0
    used_margin = 0.0
    gross = 0.0
    unpriced: list[str] = []
    seen: set[str] = set()
    for pos in positions:
        if not isinstance(pos, OpenPosition):
            raise TypeError("positions must be OpenPosition instances")
        if pos.symbol in seen:
            raise ValueError(f"duplicate open position for {pos.symbol!r}")
        seen.add(pos.symbol)
        raw_mark = marks.get(pos.symbol)
        mark = None
        if raw_mark is not None and not isinstance(raw_mark, bool):
            try:
                candidate = float(raw_mark)
            except (TypeError, ValueError):
                candidate = float("nan")
            if math.isfinite(candidate) and candidate > 0.0:
                mark = candidate
        if mark is None:
            unpriced.append(pos.symbol)
            effective_mark = pos.entry_price
        else:
            effective_mark = mark
        unrealized += unrealized_pnl(pos.entry_price, pos.quantity, pos.side, effective_mark)
        entry_costs += pos.entry_fee + pos.entry_slippage
        hold_minutes = 0.0
        if asof_ts is not None and pos.entry_time is not None:
            hold_minutes = max(0.0, (asof_ts - pos.entry_time).total_seconds() / 60.0)
        accrued_funding += funding_cost(pos.side, pos.entry_notional, rate, hold_minutes,
                                        mode=funding_mode, period_minutes=period)
        used_margin += pos.margin
        gross += pos.quantity * effective_mark

    equity = balance + unrealized - (entry_costs if include_entry_costs else 0.0) - accrued_funding
    values = (equity, used_margin, gross, accrued_funding, entry_costs, unrealized)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("non-finite account snapshot")
    return AccountSnapshot(
        realized_balance=balance, unrealized_pnl=unrealized, accrued_funding=accrued_funding,
        entry_costs=(entry_costs if include_entry_costs else 0.0), equity=equity,
        used_margin=used_margin, available_margin=equity - used_margin, gross_exposure=gross,
        unpriced_symbols=tuple(sorted(unpriced)),
    )
