"""Structured, lossless signal-stage events for offline paper diagnostics.

This module only builds JSON-safe event records. Callers decide when an
evaluation is persisted; it does not perform I/O or affect a trading decision.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any


REQUIRED_SIGNAL_STAGES = (
    "evaluation_started", "fresh_market_data", "sufficient_candle_history",
    "higher_timeframe_context", "market_regime_identified", "trend_filter",
    "liquidity_clustering", "zone_validity", "liquidity_zone_detected",
    "candidate_setup_detected", "sweep_reclaim_confirmation",
    "breakout_confirmation", "entry_confirmation", "stop_geometry",
    "opposing_zone_clearance", "setup_expiry",
    "probability_calculated", "probability_threshold", "expected_value_calculation",
    "minimum_reward_risk", "position_sizing", "minimum_exchange_order",
    "leverage_liquidation_safety", "portfolio_exposure_and_heat",
    "order_submitted", "order_filled",
)


def json_safe(value: Any):
    """Convert diagnostic values to strict JSON values without inventing data."""
    scalar_item = getattr(value, "item", None)
    # numpy scalar values expose item(); mocks and many application objects do
    # too, but calling that generic attribute can recurse indefinitely.
    if type(value).__module__.startswith("numpy") and callable(scalar_item):
        try:
            scalar = scalar_item()
        except (TypeError, ValueError):
            scalar = value
        if scalar is not value:
            return json_safe(scalar)
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return str(value)


def record_stage(events: list[dict], *, stage: str, passed: bool | None,
                 symbol: str, strategy_id: str, engine_id: str,
                 setup_id: str | None = None, direction: str | None = None,
                 reason: str | None = None, values: dict | None = None,
                 timestamp: str | None = None) -> dict:
    """Append one stage outcome, including explicit unknown/not-evaluated state."""
    if not isinstance(stage, str) or not stage.strip():
        raise ValueError("stage must be a nonempty string")
    if passed is not None and not isinstance(passed, bool):
        raise ValueError("passed must be true, false, or null")
    event = {
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "symbol": str(symbol),
        "strategy_id": str(strategy_id),
        "engine_id": str(engine_id),
        "setup_id": json_safe(setup_id),
        "direction": json_safe(direction),
        "stage": stage,
        "passed": passed,
        "reason": json_safe(reason),
        "values": json_safe(values or {}),
    }
    events.append(event)
    return event


def complete_funnel(events: list[dict], *, symbol: str, strategy_id: str,
                    engine_id: str, setup_id: str | None = None,
                    direction: str | None = None) -> list[dict]:
    """Make every standard stage explicit, marking later gates not evaluated."""
    seen = {event.get("stage") for event in events if isinstance(event, dict)}
    for stage in REQUIRED_SIGNAL_STAGES:
        if stage not in seen:
            record_stage(events, stage=stage, passed=None, symbol=symbol,
                         strategy_id=strategy_id, engine_id=engine_id,
                         setup_id=setup_id, direction=direction,
                         reason="not_evaluated:upstream_stage")
    return events
