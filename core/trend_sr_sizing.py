"""Opt-in paper sizing for trend_sr_prob: probability-scaled risk and leverage.

Used only when the paper run is started with --trend-sr-sizing (off by default).
Pure functions: no I/O, no network. Nothing here is a claim of edge.

Rules
* risk per trade   : base_risk (p_min) -> max_risk (p_full), linear in the win probability,
                     never above max_risk. This opt-in paper profile has a 10% aggregate
                     stop-risk ceiling; the normal 1% profile is unchanged when disabled.
* leverage         : lev_min (p_min) -> lev_max (p_full), linear in p, then capped per trade at
                     a side- and cost-aware isolated-margin estimate. The previous
                     symmetric leverage ceiling remains an additional cap.
* notional         : equity * risk / (stop + costs), trimmed to the notional cap. By default the
                     cap is the engine's --max-position-notional-pct and does NOT grow with
                     leverage, so at a 40% cap leverage only shrinks the margin.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from core.replay_accounting import (liquidation_distance as isolated_liquidation_distance,
                                    liquidation_price as isolated_liquidation_price)


@dataclass(frozen=True)
class SizingParams:
    p_min: float = 0.65
    p_full: float = 0.70
    base_risk: float = 0.075
    max_risk: float = 0.10
    lev_min: float = 15.0
    lev_max: float = 20.0
    maintenance: float = 0.01      # configured paper maintenance assumption
    buffer: float = 0.003
    risk_safety: float = 0.995     # plan just under the engine's 1% hard stop-risk budget

    @classmethod
    def from_config(cls, config) -> "SizingParams":
        c = config.trend_sr_sizing
        return cls(p_min=c.p_min, p_full=c.p_full, base_risk=c.base_risk, max_risk=c.max_risk,
                   lev_min=c.lev_min, lev_max=c.lev_max, buffer=c.liquidation_buffer,
                   maintenance=float(config.adaptive_leverage.maintenance_margin_rate))


def _x(p: float, prm: SizingParams) -> float:
    return min(max((p - prm.p_min) / (prm.p_full - prm.p_min), 0.0), 1.0)


def _risk_inputs(side, maintenance, entry_cost_rate, exit_cost_rate, funding_cost_rate, margin_mode):
    if margin_mode != "isolated":
        raise ValueError("only isolated margin is supported")
    if isinstance(side, bool) or side not in (-1, 1):
        raise ValueError("side must be +1 or -1")
    vals = (maintenance, entry_cost_rate, exit_cost_rate, funding_cost_rate)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and math.isfinite(v) and v >= 0 for v in vals):
        raise ValueError("explicit finite nonnegative maintenance and cost rates required")
    if maintenance + exit_cost_rate >= 1:
        raise ValueError("maintenance and closing costs must sum to less than one")


def liquidation_distance(leverage: float, prm: SizingParams = SizingParams(), *,
                         side=None, entry_cost_rate=None, exit_cost_rate=None,
                         funding_cost_rate=None, margin_mode="isolated") -> float:
    """Estimated isolated adverse distance, using the offline replay boundary.

    Rates are fractions of entry notional for entry/funding and mark notional
    for closing costs. Closing costs include any conservative exit slippage.
    This is a paper estimate, not an exchange liquidation quote.
    """
    _risk_inputs(side, prm.maintenance, entry_cost_rate, exit_cost_rate, funding_cost_rate, margin_mode)
    if isinstance(leverage, bool) or not isinstance(leverage, (int, float)) or not math.isfinite(leverage) or leverage < 1:
        raise ValueError("leverage must be finite and at least 1")
    return isolated_liquidation_distance(leverage, prm.maintenance, side=side,
        entry_cost_rate=entry_cost_rate, exit_cost_rate=exit_cost_rate,
        funding_cost_rate=funding_cost_rate)


def max_leverage_for_stop(stop_frac: float, prm: SizingParams = SizingParams(), *,
                          side=None, entry_cost_rate=None, exit_cost_rate=None,
                          funding_cost_rate=None, margin_mode="isolated") -> float:
    """Maximum leverage for a buffered stop, capped by the previous ceiling."""
    _risk_inputs(side, prm.maintenance, entry_cost_rate, exit_cost_rate, funding_cost_rate, margin_mode)
    if (isinstance(stop_frac, bool) or not isinstance(stop_frac, (int, float))
            or not math.isfinite(stop_frac) or stop_frac <= 0
            or not isinstance(prm.buffer, (int, float)) or not math.isfinite(prm.buffer)
            or prm.buffer < 0):
        raise ValueError("invalid stop or liquidation buffer")
    m = prm.maintenance + exit_cost_rate
    required = entry_cost_rate + funding_cost_rate + m + (stop_frac + prm.buffer) * (1 - side * m)
    previous_ceiling = 1.0 / (stop_frac + prm.maintenance + prm.buffer)
    return min(previous_ceiling, 1.0 / required)


def estimated_liquidation_price(entry, quantity, side, leverage, prm, *, margin_mode="isolated",
                                entry_cost_rate=None, exit_cost_rate=None, funding_cost_rate=None):
    """Estimated isolated boundary; quantity cancels for linear contracts."""
    _risk_inputs(side, prm.maintenance, entry_cost_rate, exit_cost_rate, funding_cost_rate, margin_mode)
    if isinstance(leverage, bool) or not isinstance(leverage, (int, float)) or not math.isfinite(leverage) or leverage < 1:
        raise ValueError("leverage must be finite and at least 1")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and math.isfinite(v) and v > 0 for v in (entry, quantity)):
        raise ValueError("positive finite entry and quantity required")
    return isolated_liquidation_price(entry, side, leverage, prm.maintenance,
        entry_cost_rate=entry_cost_rate, exit_cost_rate=exit_cost_rate,
        funding_cost_rate=funding_cost_rate)


def liquidation_cost_rates(config, *, entry_fill=False):
    """Paper cost rates; omit entry slippage when entry is already a filled price."""
    bt = config.backtest
    maker = config.execution.entry_mode == "maker"
    values = (bt.maker_fee if maker else bt.taker_fee, 0.0 if maker else bt.slippage,
              bt.taker_fee, bt.slippage, bt.funding_rate, config.risk.max_hold_time_minutes)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values):
        raise ValueError("missing or invalid liquidation cost inputs")
    entry_fee, entry_slip, exit_fee, exit_slip, funding, minutes = values
    if min(entry_fee, entry_slip, exit_fee, exit_slip, minutes) < 0:
        raise ValueError("negative liquidation cost inputs")
    return dict(entry_cost_rate=entry_fee + (0.0 if entry_fill else entry_slip),
                exit_cost_rate=exit_fee + exit_slip,
                funding_cost_rate=abs(funding) * minutes / 480.0)


def size_trade(equity: float, p: float, ev: float, stop_frac: float, cost_rt: float,
               notional_cap_frac: float, prm: SizingParams = SizingParams(),
               cap_scales_with_leverage: bool = False, *, side=None, entry_cost_rate=None,
               exit_cost_rate=None, funding_cost_rate=None, margin_mode="isolated",
               max_notional_frac=None) -> dict:
    zero = {"notional": 0.0, "margin": 0.0, "leverage": 0.0, "risk_frac": 0.0, "reason": ""}
    vals = (equity, p, ev, stop_frac, cost_rt, notional_cap_frac)
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
        return {**zero, "reason": "non_finite_input"}
    if equity <= 0 or stop_frac <= 0 or cost_rt < 0 or notional_cap_frac <= 0:
        return {**zero, "reason": "bad_input"}
    if ev <= 0 or p < prm.p_min:
        return {**zero, "reason": "no_edge"}
    x = _x(p, prm)
    risk_frac = min(prm.base_risk + (prm.max_risk - prm.base_risk) * x, prm.max_risk)
    try:
        risk_cap = max_leverage_for_stop(stop_frac, prm, side=side,
            entry_cost_rate=entry_cost_rate, exit_cost_rate=exit_cost_rate,
            funding_cost_rate=funding_cost_rate, margin_mode=margin_mode)
    except ValueError:
        return {**zero, "reason": "invalid_liquidation_inputs"}
    if risk_cap < prm.lev_min:
        return {**zero, "reason": "stop_cannot_support_minimum_configured_leverage"}
    lev = min(prm.lev_min + (prm.lev_max - prm.lev_min) * x, risk_cap)
    if lev < 1.0:
        return {**zero, "reason": "stop_beyond_liquidation_even_at_1x"}
    notional = equity * risk_frac * prm.risk_safety / (stop_frac + cost_rt)
    cap = equity * notional_cap_frac * (lev if cap_scales_with_leverage else 1.0)
    if max_notional_frac is not None:
        if (not isinstance(max_notional_frac, (int, float)) or
                not math.isfinite(max_notional_frac) or max_notional_frac <= 0):
            return {**zero, "reason": "bad_notional_cap"}
        cap = min(cap, equity * float(max_notional_frac))
    notional = min(notional, cap)
    return {"notional": notional, "margin": notional / lev, "leverage": lev,
            "risk_frac": risk_frac, "reason": "ok"}


def plan_entry(config, risk_manager, setup) -> dict:
    """Plan one paper entry from a strategy setup (confidence = win probability)."""
    deny = lambda why: {"allowed": False, "reason": why}  # noqa: E731
    try:
        prm = SizingParams.from_config(config)
        liq_costs = liquidation_cost_rates(config)
    except (AttributeError, TypeError, ValueError):
        return deny("invalid_liquidation_inputs")
    try:
        entry, stop, target = float(setup.entry_price), float(setup.stop_loss), float(setup.take_profit)
        p = float(setup.confidence)
    except (TypeError, ValueError):
        return deny("non_numeric_setup")
    if not all(math.isfinite(v) and v > 0 for v in (entry, stop, target)) or not math.isfinite(p):
        return deny("non_finite_setup")
    if getattr(setup.signal, "value", None) not in ("LONG", "SHORT"):
        return deny("invalid_side")
    side = 1 if setup.signal.value == "LONG" else -1
    if (entry - stop) * side <= 0 or (target - entry) * side <= 0:
        return deny("stop_or_target_on_wrong_side")
    equity = float(risk_manager.current_equity())
    cost_rt = float(risk_manager.stop_costs_per_unit(entry, stop)) / entry
    stop_frac = abs(entry - stop) / entry
    net_rr = (abs(target - entry) / entry - cost_rt) / (stop_frac + cost_rt)
    non_target_r = getattr(setup, "non_target_r", -1.0)
    if not isinstance(non_target_r, (int, float)) or not math.isfinite(non_target_r):
        return deny("invalid_outcome_estimate")
    ev = p * net_rr + (1.0 - p) * non_target_r
    # This cap is a portfolio margin fraction. Convert it to a notional cap
    # using the selected leverage; the stop-risk budget may still size below it.
    r = size_trade(equity, p, ev, stop_frac, cost_rt,
                   float(config.trend_sr_sizing.max_margin_allocation_pct), prm,
                   cap_scales_with_leverage=True, side=side,
                   max_notional_frac=float(config.risk.max_position_size_pct), **liq_costs)
    if r["notional"] <= 0:
        return {**deny(r["reason"]), "p": p, "ev": ev}
    # Belt and braces: the stop plus buffer must sit inside the liquidation distance.
    distance = liquidation_distance(r["leverage"], prm, side=side, **liq_costs)
    if stop_frac + prm.buffer > distance + 1e-12:
        return {**deny("stop_beyond_liquidation_distance"), "p": p, "ev": ev}
    quantity = r["notional"] / entry
    return {"allowed": True, "reason": "ok", "quantity": quantity, "notional": r["notional"],
            "margin": r["margin"], "leverage": r["leverage"], "risk_frac": r["risk_frac"],
            "planned_stop_risk": quantity * (abs(entry - stop) + cost_rt * entry),
            "p": p, "ev": ev, "equity": equity, "stop_frac": stop_frac,
            "liquidation_distance": distance}
