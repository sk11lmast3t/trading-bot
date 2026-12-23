"""Opt-in early profit exit for trend_sr_prob paper runs (--trend-sr-early-exit-r).

Pure helpers only. The net estimate uses the same formula the paper engine uses
when it closes a trade (gross PnL minus entry costs, exit fee and slippage, and
funding), so the threshold is compared with what the trade would actually book.
"""
import math


def _finite(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def estimate_net_pnl(side, entry, price, contracts, *, entry_fee=0.0, entry_slippage=0.0,
                     exit_fee_rate=0.0, exit_slippage_rate=0.0, funding_rate=0.0,
                     hold_minutes=0.0):
    """Net PnL if the position were closed at ``price`` now."""
    entry, price, contracts = _finite(entry), _finite(price), _finite(contracts)
    gross = (price - entry) * contracts if side == "long" else (entry - price) * contracts
    exit_fee = price * contracts * max(_finite(exit_fee_rate), 0.0)
    exit_slippage = price * contracts * max(_finite(exit_slippage_rate), 0.0)
    funding = entry * contracts * abs(_finite(funding_rate)) * max(_finite(hold_minutes), 0.0) / 480.0
    return (gross - max(_finite(entry_fee), 0.0) - max(_finite(entry_slippage), 0.0)
            - exit_fee - exit_slippage - funding)


def stop_risk(entry, stop, contracts, planned=None):
    """One R in quote currency: the planned stop risk if known, else the stop distance."""
    planned = _finite(planned, 0.0)
    if planned > 0:
        return planned
    distance = abs(_finite(entry) - _finite(stop)) * _finite(contracts)
    return distance if distance > 0 else None


def early_exit_due(net_pnl, risk, r_multiple):
    """True when net PnL after all costs has reached r_multiple times one R."""
    risk, r_multiple, net_pnl = _finite(risk, 0.0), _finite(r_multiple, 0.0), _finite(net_pnl, float("-inf"))
    if risk <= 0 or r_multiple <= 0:
        return False
    return net_pnl >= r_multiple * risk


def stagnation_due(net_pnl, risk, hold_minutes, hours, band_r):
    """True when a trade held for at least ``hours`` is still stalled near its entry.

    Stalled means net PnL after costs is within +/- band_r times one R. Trades that
    are further in profit or further in loss are left to the target, the stop or the
    early profit exit.
    """
    risk, hours, band_r = _finite(risk, 0.0), _finite(hours, 0.0), _finite(band_r, 0.0)
    if risk <= 0 or hours <= 0 or band_r <= 0:
        return False
    if _finite(hold_minutes, 0.0) < hours * 60.0:
        return False
    net = _finite(net_pnl, float("nan"))
    return math.isfinite(net) and abs(net) <= band_r * risk
