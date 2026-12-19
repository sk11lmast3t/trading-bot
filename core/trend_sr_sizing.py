"""Opt-in paper sizing for trend_sr_prob: probability-scaled risk and leverage.

Used only when the paper run is started with --trend-sr-sizing (off by default).
Pure functions: no I/O, no network. Nothing here is a claim of edge.

Rules
* risk per trade   : base_risk (p_min) -> max_risk (p_full), linear in the win probability,
                     never above max_risk. The engine's own 1% stop-risk budget still applies.
* leverage         : lev_min (p_min) -> lev_max (p_full), linear in p, then capped per trade at
                     1 / (stop + maintenance + buffer) so the stop always sits inside the
                     liquidation distance (1/leverage - maintenance).
* notional         : equity * risk / (stop + costs), trimmed to the notional cap. By default the
                     cap is the engine's --max-position-notional-pct and does NOT grow with
                     leverage, so at a 40% cap leverage only shrinks the margin.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SizingParams:
    p_min: float = 0.45
    p_full: float = 0.75
    base_risk: float = 0.0025
    max_risk: float = 0.01
    lev_min: float = 7.0
    lev_max: float = 30.0
    maintenance: float = 0.01      # same source as the paper engine's liquidation price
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


def max_leverage_for_stop(stop_frac: float, prm: SizingParams = SizingParams()) -> float:
    """Highest leverage whose liquidation distance still clears the stop plus the buffer."""
    return 1.0 / (stop_frac + prm.maintenance + prm.buffer)


def liquidation_distance(leverage: float, prm: SizingParams = SizingParams()) -> float:
    return 1.0 / leverage - prm.maintenance


def size_trade(equity: float, p: float, ev: float, stop_frac: float, cost_rt: float,
               notional_cap_frac: float, prm: SizingParams = SizingParams(),
               cap_scales_with_leverage: bool = False) -> dict:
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
    lev = min(prm.lev_min + (prm.lev_max - prm.lev_min) * x, max_leverage_for_stop(stop_frac, prm))
    if lev < 1.0:
        return {**zero, "reason": "stop_beyond_liquidation_even_at_1x"}
    notional = equity * risk_frac * prm.risk_safety / (stop_frac + cost_rt)
    cap = equity * notional_cap_frac * (lev if cap_scales_with_leverage else 1.0)
    notional = min(notional, cap)
    return {"notional": notional, "margin": notional / lev, "leverage": lev,
            "risk_frac": risk_frac, "reason": "ok"}


def plan_entry(config, risk_manager, setup) -> dict:
    """Plan one paper entry from a strategy setup (confidence = win probability)."""
    deny = lambda why: {"allowed": False, "reason": why}  # noqa: E731
    prm = SizingParams.from_config(config)
    try:
        entry, stop, target = float(setup.entry_price), float(setup.stop_loss), float(setup.take_profit)
        p = float(setup.confidence)
    except (TypeError, ValueError):
        return deny("non_numeric_setup")
    if not all(math.isfinite(v) and v > 0 for v in (entry, stop, target)) or not math.isfinite(p):
        return deny("non_finite_setup")
    side = 1 if setup.signal.value == "LONG" else -1
    if (entry - stop) * side <= 0 or (target - entry) * side <= 0:
        return deny("stop_or_target_on_wrong_side")
    equity = float(risk_manager.current_equity())
    cost_rt = float(risk_manager.stop_costs_per_unit(entry, stop)) / entry
    stop_frac = abs(entry - stop) / entry
    net_rr = (abs(target - entry) / entry - cost_rt) / (stop_frac + cost_rt)
    ev = p * net_rr - (1.0 - p)
    r = size_trade(equity, p, ev, stop_frac, cost_rt, float(config.risk.max_position_size_pct), prm)
    if r["notional"] <= 0:
        return {**deny(r["reason"]), "p": p, "ev": ev}
    # Belt and braces: the stop plus buffer must sit inside the liquidation distance.
    if stop_frac + prm.buffer > liquidation_distance(r["leverage"], prm) + 1e-12:
        return {**deny("stop_beyond_liquidation_distance"), "p": p, "ev": ev}
    quantity = r["notional"] / entry
    return {"allowed": True, "reason": "ok", "quantity": quantity, "notional": r["notional"],
            "margin": r["margin"], "leverage": r["leverage"], "risk_frac": r["risk_frac"],
            "planned_stop_risk": quantity * (abs(entry - stop) + cost_rt * entry),
            "p": p, "ev": ev, "equity": equity, "stop_frac": stop_frac,
            "liquidation_distance": liquidation_distance(r["leverage"], prm)}
