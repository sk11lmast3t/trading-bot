"""Live (paper) wrapper for core/trend_sr_prob.py: one decision per completed 1h bar.

PAPER RESEARCH ONLY. Selected with `--strategy trend_sr_prob`; no other run loads
this file. It uses the strict completed-candle HTF bridge for its 1h/4h/1d
frames. The strategy consumes those exact frames and computes only the current
setup; it does not append synthetic future candles or simulate future outcomes.
The executable quote is checked separately by the paper execution path and is
not a guaranteed fill.

Needs a saved model: models/trend_sr_prob_model.json, written by
scripts/train_trend_sr_prob.py from the SEARCH partition only. If the file is
missing or does not match FEATURES, construction fails and nothing trades.

Run with --timeframe 5m and --hold-minutes 4320 (72h, the backtest's max hold),
otherwise the engine's default 30-minute time exit applies. Its legacy final
model input is permanently neutral to preserve saved artifact dimensions.
"""
from __future__ import annotations

import json
import hashlib
import logging
import os
import copy
import threading

import numpy as np
import pandas as pd

from core.strategies import BaseStrategy, Signal, TradeSetup
from core.signal_funnel import record_stage
from core.htf_context import compute_htf_context
from core.trend_sr_prob import (
    FEATURES, STRATEGY_FEATURE_VERSION, Costs, LogisticModel, Params,
    expected_value, generate_samples,
)

logger = logging.getLogger(__name__)

MIN_5M_BARS = 6000                       # 500 hourly bars = the zone lookback
DEFAULT_MODEL_PATH = os.path.join("models", "trend_sr_prob_model.json")


def _model_digest(payload: dict) -> str:
    body = dict(payload)
    meta = dict(body.get("meta") or {})
    meta.pop("model_sha256", None)
    body["meta"] = meta
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def executable_entry(setup, book, *, now=None, max_age_ms=10000):
    """Return the executable top-of-book reference, or reject an invalid gap."""
    if not isinstance(book, dict):
        return None
    stamp = book.get("timestamp")
    if stamp is not None:
        now_ms = pd.Timestamp.now(tz="UTC").timestamp() * 1000 if now is None else float(now)
        if not isinstance(stamp, (int, float)) or not 0 <= now_ms - stamp <= max_age_ms:
            return None
    try:
        bid, bid_size = map(float, book["bids"][0][:2])
        ask, ask_size = map(float, book["asks"][0][:2])
        if not all(np.isfinite(v) and v > 0 for v in (bid, ask, bid_size, ask_size)) or bid > ask:
            return None
        price = ask if setup.signal == Signal.LONG else bid
        side = 1 if setup.signal == Signal.LONG else -1
        if (price - setup.stop_loss) * side <= 0 or (setup.take_profit - price) * side <= 0:
            return None
        return price
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def save_model(model: LogisticModel, path: str, meta: dict | None = None) -> None:
    payload = {
        "features": list(FEATURES), "fitted": bool(model.fitted),
        "base_rate": float(model.base_rate),
        "mu": None if model.mu is None else [float(x) for x in model.mu],
        "sd": None if model.sd is None else [float(x) for x in model.sd],
        "w": None if model.w is None else [float(x) for x in model.w],
        "meta": dict(meta or {}),
    }
    payload["meta"].pop("model_sha256", None)
    payload["meta"]["model_sha256"] = _model_digest(payload)
    with open(path, "x", encoding="utf-8") as fh:        # refuses to overwrite
        json.dump(payload, fh, indent=2)


def load_model(path: str) -> LogisticModel:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    recorded_digest = (data.get("meta") or {}).get("model_sha256")
    if recorded_digest is not None and recorded_digest != _model_digest(data):
        raise ValueError("model artifact hash does not match its contents")
    artifact_features = list(data.get("features", []))
    legacy_features = [*FEATURES[:-1], "whale"]
    if artifact_features not in (list(FEATURES), legacy_features):
        raise ValueError("model file features do not match core.trend_sr_prob.FEATURES")
    model = LogisticModel()
    model.base_rate = float(data["base_rate"])
    if not isinstance(data.get("fitted"), bool) or not data["fitted"]:
        raise ValueError("model must be fitted")
    model.fitted = True
    if not np.isfinite(model.base_rate) or not 0 <= model.base_rate <= 1:
        raise ValueError("invalid model base rate")
    if model.fitted:
        model.mu = np.array(data["mu"], float)
        model.sd = np.array(data["sd"], float)
        model.w = np.array(data["w"], float)
        if (model.mu.shape != (len(FEATURES),) or model.sd.shape != (len(FEATURES),)
                or model.w.shape != (len(FEATURES) + 1,)):
            raise ValueError("model file has the wrong dimensions")
        if (model.mu.ndim != 1 or model.sd.ndim != 1 or model.w.ndim != 1
                or not all(np.isfinite(v).all() for v in (model.mu, model.sd, model.w))
                or (model.sd <= 0).any()):
            raise ValueError("model contains invalid numerical values")
    model.meta = data.get("meta") or {}
    return model


def latest_setup_sample(df5: pd.DataFrame, params: Params, costs: Costs, *, asof=None,
                        diagnostics: dict | None = None, symbol: str = ""):
    """(sample, reason). `sample` is the generate_samples() record for the newest
    completed 1h bar, or None with the reason no setup was produced."""
    events = diagnostics.setdefault("events", []) if diagnostics is not None else []
    strategy_id = "trend_sr_prob"
    engine_id = "single_strategy"

    def stage(name, passed, reason=None, values=None, direction=None):
        record_stage(events, stage=name, passed=passed, symbol=symbol,
                     strategy_id=strategy_id, engine_id=engine_id,
                     setup_id=(diagnostics or {}).get("setup_id"), direction=direction,
                     reason=reason, values=values)

    def no_candidate(reason):
        stage("candidate_setup_detected", None,
              f"not_evaluated:{reason}")
        stage("setup_expiry", None, "not_evaluated:no_candidate")
        stage("probability_calculated", None,
              "not_evaluated:no_candidate")
        stage("expected_value_calculation", None,
              "not_evaluated:no_candidate")

    stage("evaluation_started", True)
    available = isinstance(df5, pd.DataFrame) and not df5.empty
    stage("market_data_present", available,
          None if available else "no_candle_data_returned",
          {"rows": len(df5) if isinstance(df5, pd.DataFrame) else 0})
    if not available:
        no_candidate("no_candle_data_returned")
        return None, "no_candle_data_returned"
    idx = pd.DatetimeIndex(df5.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    if len(idx) < MIN_5M_BARS:
        stage("sufficient_candle_history", False, "not_enough_bars",
              {"found": len(idx), "required": MIN_5M_BARS})
        no_candidate("not_enough_bars")
        return None, "not_enough_bars"
    stage("sufficient_candle_history", True,
          values={"found": len(idx), "required": MIN_5M_BARS})
    t_end = idx[-1] + pd.Timedelta("5min")
    if asof is not None:
        now = pd.Timestamp(asof)
        if now.tzinfo is not None:
            now = now.tz_convert("UTC").tz_localize(None)
        if now < t_end or now - t_end >= pd.Timedelta("10min"):
            stage("fresh_market_data", False, "stale_or_forming_data",
                  {"asof": now.isoformat(), "last_bar_close": t_end.isoformat()})
            no_candidate("stale_or_forming_data")
            return None, "stale_or_forming_data"
        stage("fresh_market_data", True,
              values={"asof": now.isoformat(), "last_bar_close": t_end.isoformat()})
    else:
        stage("fresh_market_data", True, values={"last_bar_close": t_end.isoformat()})
    if t_end.minute != 0 or t_end.second != 0:
        stage("hourly_evaluation_boundary", False, "not_hour_boundary",
              {"bar_close": t_end.isoformat()})
        no_candidate("not_hour_boundary")
        return None, "not_hour_boundary"
    stage("hourly_evaluation_boundary", True, values={"bar_close": t_end.isoformat()})
    base = df5[["open", "high", "low", "close", "volume"]].astype(float).copy()
    base.index = idx
    context = compute_htf_context(
        base, t_end, min_bars={"1h": 500, "4h": 125, "1d": 3})
    if not context.valid:
        stage("higher_timeframe_context", False, "invalid_htf_context",
              {"asof": t_end.isoformat()})
        no_candidate("invalid_htf_context")
        return None, "invalid_htf_context"
    stage("higher_timeframe_context", True,
          values={"asof": context.asof.isoformat(),
                  "bars_1h": len(context.frames["1h"]),
                  "bars_4h": len(context.frames["4h"]),
                  "bars_1d": len(context.frames["1d"])})
    generation = {}
    samples, _ = generate_samples(
        base, "", params, costs,
        start=t_end, end=t_end + pd.Timedelta("1s"),
        htf_context=context, live_decision=True, diagnostics=generation)
    if diagnostics is not None:
        diagnostics["generation"] = generation
        diagnostics["asof"] = t_end.isoformat()
    counts = generation.get("generation_counts", {})
    stage("market_regime_identified", counts.get("regime_identified", 0) > 0,
          None if counts.get("regime_identified", 0) > 0 else "regime_unavailable",
          {"bars_evaluated": counts.get("regime_identified", 0),
           "regime1_up": counts.get("regime1_up", 0),
           "regime1_down": counts.get("regime1_down", 0),
           "regime1_range": counts.get("regime1_range", 0),
           "regime4_up": counts.get("regime4_up", 0),
           "regime4_down": counts.get("regime4_down", 0),
           "regime4_range": counts.get("regime4_range", 0)})
    cluster_seen = counts.get("liquidity_clusters", 0) > 0
    stage("liquidity_clustering",
          bool(cluster_seen) if counts.get("reaction", 0) else None,
          (None if cluster_seen else "no_confirmed_liquidity_clusters")
          if counts.get("reaction", 0) else "not_evaluated:no_directional_reaction",
          {"clusters": counts.get("liquidity_clusters", 0),
           "below_touch_threshold": counts.get("clusters_below_touch_threshold", 0)})
    valid_zone = counts.get("zone_valid_bars", 0) > 0
    stage("zone_validity", bool(valid_zone) if cluster_seen else None,
          None if valid_zone else ("cluster_below_minimum_touches" if cluster_seen else
                                   "not_evaluated:no_confirmed_cluster"),
          {"valid_zones": counts.get("zone_valid", 0),
           "minimum_touches": params.min_touches})
    trend_evaluated = counts.get("trend_filter_evaluated", 0) > 0
    trend_blocked = counts.get("trend_blocked_side", 0) > 0
    trend_passed = counts.get("trend_filter_passed", 0) > 0
    blocked_direction = ("LONG" if counts.get("trend_blocked_long", 0) else
                         "SHORT" if counts.get("trend_blocked_short", 0) else None)
    stage("trend_filter", trend_passed if trend_evaluated else None,
          ("daily_macro_countertrend_rejection" if not trend_passed else
           "some_countertrend_reactions_rejected" if trend_blocked else None) if trend_evaluated else
          ("not_evaluated:no_directional_reaction" if not trend_evaluated else None),
          {"daily_macro_up": counts.get("daily_macro_up", 0),
           "daily_macro_down": counts.get("daily_macro_down", 0),
           "daily_macro_flat": counts.get("daily_macro_flat", 0),
           "trend_blocked_long": counts.get("trend_blocked_long", 0),
           "trend_blocked_short": counts.get("trend_blocked_short", 0),
           "evaluated": counts.get("trend_filter_evaluated", 0),
           "passed": counts.get("trend_filter_passed", 0),
           "countertrend_reactions": counts.get("trend_countertrend_reaction", 0)},
          direction=blocked_direction)
    stage("liquidity_zone_detected", counts.get("zone_detected", 0) > 0,
          None if counts.get("zone_detected", 0) > 0 else "no_eligible_zone",
          {"zones_detected": counts.get("zone_detected", 0),
           "zone_candidates": counts.get("zone_candidate", 0),
           "generator_counts": counts})
    stage("entry_confirmation", counts.get("trigger_confirmed", 0) > 0,
          None if counts.get("trigger_confirmed", 0) > 0 else "no_confirmed_reclaim_or_breakout",
          {"confirmed": counts.get("trigger_confirmed", 0),
           "missing": counts.get("trigger_missing", 0)})
    trigger_evaluated = counts.get("zone_candidate", 0) > 0
    sweep_ok = counts.get("sweep_reclaim_confirmed", 0) > 0
    breakout_ok = counts.get("breakout_confirmed", 0) > 0
    stage("sweep_reclaim_confirmation", sweep_ok if trigger_evaluated else None,
          None if sweep_ok else ("no_volume_confirmed_sweep_and_reclaim" if trigger_evaluated
                                 else "not_evaluated:no_retested_zone"),
          {"confirmed": counts.get("sweep_reclaim_confirmed", 0),
           "selected_setups": counts.get("sweep_setup", 0)})
    stage("breakout_confirmation", breakout_ok if trigger_evaluated else None,
          None if breakout_ok else ("no_volume_confirmed_breakout" if trigger_evaluated
                                    else "not_evaluated:no_retested_zone"),
          {"confirmed": counts.get("breakout_confirmed", 0),
           "selected_setups": counts.get("breakout_setup", 0)})
    stop_valid = counts.get("stop_valid", 0) > 0
    stop_eval = counts.get("stop_geometry_evaluated", 0) > 0
    stage("stop_geometry", stop_valid if stop_eval else None,
          None if stop_valid else ("stop_outside_configured_geometry" if stop_eval
                                   else "not_evaluated:no_trigger"),
          {"evaluated": counts.get("stop_geometry_evaluated", 0),
           "valid": counts.get("stop_valid", 0),
           "too_tight": counts.get("stop_too_tight", 0),
           "too_wide": counts.get("stop_too_wide", 0),
           "minimum_stop_fraction": params.min_stop_frac,
           "maximum_stop_fraction": params.max_stop_frac})
    opposing_clear = counts.get("opposing_zone_clear", 0) > 0
    opposing_evaluated = (counts.get("opposing_zone_clear", 0) +
                          counts.get("blocked_by_opposing_zone", 0)) > 0
    stage("opposing_zone_clearance", opposing_clear if opposing_evaluated else None,
          None if opposing_clear else ("blocked_by_near_opposing_zone" if opposing_evaluated
                                       else "not_evaluated:no_valid_stop"),
          {"cleared": counts.get("opposing_zone_clear", 0),
           "blocked": counts.get("blocked_by_opposing_zone", 0)})
    rr_evaluated = counts.get("opposing_zone_clear", 0) > 0
    rr_passed = counts.get("net_rr_pass", 0) > 0
    stage("minimum_reward_risk", rr_passed if rr_evaluated else None,
          None if rr_passed else ("poor_net_rr" if rr_evaluated else
                                  "not_evaluated:no_stop_valid_setup"),
          {"rr_evaluated": rr_evaluated,
           "passing_setups": counts.get("net_rr_pass", 0),
           "minimum_net_rr": params.min_net_rr})
    if not samples:
        stage("candidate_setup_detected", False, "no_setup",
              {"generator_counts": counts})
        stage("probability_calculated", None, "not_evaluated:no_candidate")
        stage("expected_value_calculation", None, "not_evaluated:no_candidate")
        return None, "no_setup"
    sample = samples[0]
    direction = "LONG" if sample["side"] == 1 else "SHORT"
    setup_id = f"{symbol}:{sample['decision_time'].isoformat()}:{direction}"
    if diagnostics is not None:
        diagnostics["setup_id"] = setup_id
        diagnostics["candidate"] = {
            "direction": direction,
            "entry": sample["entry_ref_1h"], "stop": sample["stop"],
            "target": sample["target"], "net_rr": sample["net_rr"],
            "stop_frac": sample["stop_frac"], "target_r": sample["target_r"],
            "trigger_5m": sample["trigger_5m"], "regime1": sample["regime1"],
            "regime4": sample["regime4"], "align1": sample["align1"],
            "zone": {"lo": sample["zone_lo"], "hi": sample["zone_hi"],
                     "mid": sample["zone_mid"], "touches": sample["zone_touches"]},
        }
    stage("candidate_setup_detected", True, values={
        "net_rr": sample["net_rr"], "stop_frac": sample["stop_frac"],
        "target_r": sample["target_r"], "trigger_5m": sample["trigger_5m"],
        "regime1": sample["regime1"], "regime4": sample["regime4"],
        "zone": {"lo": sample["zone_lo"], "hi": sample["zone_hi"],
                 "mid": sample["zone_mid"], "touches": sample["zone_touches"]}},
        direction=direction)
    stage("setup_expiry", True, reason="same_evaluation_immediate_quote_only",
          values={"policy": "not_queued",
                  "decision_time": sample["decision_time"].isoformat(),
                  "expires_after": "current_evaluation_quote_check"}, direction=direction)
    return sample, "setup"


def decide_from_sample(sample: dict, p: float, params: Params, non_target_r=-1.0):
    """Same gates as run_portfolio: probability floor (higher against the trend)
    and positive expected value. Returns (take, ev, reason)."""
    need = params.p_counter if sample["align1"] == -1 else params.p_min
    if p < need:
        return False, 0.0, "counter_trend_low_p" if sample["align1"] == -1 else "p_below_min"
    if not np.isfinite(p) or not 0 <= p <= 1 or not np.isfinite(non_target_r):
        return False, 0.0, "invalid_probability_or_outcome"
    ev = expected_value(p, sample["net_rr"], non_target_r)
    if ev <= 0:
        return False, ev, "ev_not_positive"
    return True, ev, "take"


class TrendSrProbStrategy(BaseStrategy):
    lookback_bars = MIN_5M_BARS + 100

    def __init__(self, config, model_path: str | None = None, flow_provider=None):
        super().__init__(config)
        if getattr(config, "mode", "paper") != "paper":
            raise ValueError("trend_sr_prob is paper-only")
        self.name = "trend_sr_prob"
        self.params, self.costs = Params(), Costs()
        self.model = load_model(model_path or DEFAULT_MODEL_PATH)
        if self.model.meta.get("feature_version") != STRATEGY_FEATURE_VERSION:
            raise ValueError("model feature version does not match strategy")
        value = self.model.meta.get("non_target_r")
        if not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError("model lacks trained non-target outcome estimates")
        self.non_target_r = float(value)
        self.last_reason = ""
        self.last_p = None
        self.last_diagnostic = {}
        self._last_diagnostics = {}
        self._diagnostic_lock = threading.RLock()
        self._short_history_calls = 0
        self.clock = lambda: pd.Timestamp.now(tz="UTC")
        # Optional independent confirmation. The trained model continues to
        # receive its training-time neutral feature until retrained on flow.
        self.flow_provider = flow_provider
        self.last_flow = None

    def analyze_for_symbol(self, df, symbol):
        setup = self.analyze(df, symbol=symbol)
        if self.flow_provider is None or setup.signal not in (Signal.LONG, Signal.SHORT):
            return setup
        try:
            self.last_flow = self.flow_provider.signal_detail(symbol, self.clock())
            side = 1 if setup.signal == Signal.LONG else -1
            if self.last_flow.value is not None and side * self.last_flow.value > 0:
                return setup
        except (ValueError, TypeError, KeyError):
            self.last_flow = None
        self.last_reason = "flow_unavailable_or_conflicting"
        diagnostic = self.diagnostic_for_symbol(symbol)
        record_stage(diagnostic.setdefault("events", []),
                     stage="flow_confirmation", passed=False, symbol=symbol,
                     strategy_id=self.name, engine_id="single_strategy",
                     setup_id=diagnostic.get("setup_id"),
                     direction=("LONG" if setup.signal == Signal.LONG else "SHORT"),
                     reason=self.last_reason)
        diagnostic["primary_rejection_reason"] = self.last_reason
        self._store_diagnostic(symbol, diagnostic)
        return TradeSetup(Signal.HOLD)

    def _store_diagnostic(self, symbol, diagnostic):
        with self._diagnostic_lock:
            self._last_diagnostics[str(symbol)] = diagnostic
            self.last_diagnostic = diagnostic

    def diagnostic_for_symbol(self, symbol):
        with self._diagnostic_lock:
            return copy.deepcopy(self._last_diagnostics.get(str(symbol), {}))

    def analyze(self, df: pd.DataFrame, symbol="") -> TradeSetup:
        diagnostics = {"events": [], "strategy_id": self.name,
                       "engine_id": "single_strategy"}
        sample, why = latest_setup_sample(
            df, self.params, self.costs, asof=self.clock(),
            diagnostics=diagnostics, symbol=symbol)
        self.last_reason, self.last_p = why, None
        if why == "not_enough_bars":
            if self._short_history_calls % 500 == 0:
                logger.warning("trend_sr_prob: only %d candles, need %d; no signals until the "
                               "exchange returns more history (is the fetch capped?)",
                               len(df), MIN_5M_BARS)
            self._short_history_calls += 1
        if sample is None:
            diagnostics["primary_rejection_reason"] = why
            diagnostics["probability_semantics"] = self.model.meta.get("probability_event")
            diagnostics["probability_calibration"] = "not_independently_oos_validated"
            self._store_diagnostic(symbol, diagnostics)
            return TradeSetup(Signal.HOLD)
        p = float(self.model.predict(np.array(sample["features"], float))[0])
        take, ev, reason = decide_from_sample(sample, p, self.params, self.non_target_r)
        self.last_reason, self.last_p = reason, p
        direction = "LONG" if sample["side"] == 1 else "SHORT"
        need = self.params.p_counter if sample["align1"] == -1 else self.params.p_min
        threshold_passed = bool(np.isfinite(p) and p >= need)
        diagnostics["probability"] = p
        diagnostics["probability_threshold"] = need
        diagnostics["expected_value_r"] = ev if threshold_passed else None
        diagnostics["probability_semantics"] = self.model.meta.get("probability_event")
        diagnostics["probability_calibration"] = "not_independently_oos_validated"
        record_stage(diagnostics["events"], stage="probability_calculated",
                     passed=bool(np.isfinite(p)), symbol=symbol, strategy_id=self.name,
                     engine_id="single_strategy", setup_id=diagnostics.get("setup_id"),
                     direction=direction, reason=None if np.isfinite(p) else "invalid_probability",
                     values={"value": p,
                             "semantics": diagnostics["probability_semantics"],
                             "calibration": diagnostics["probability_calibration"]})
        record_stage(diagnostics["events"], stage="probability_threshold",
                     passed=threshold_passed, symbol=symbol, strategy_id=self.name,
                     engine_id="single_strategy", setup_id=diagnostics.get("setup_id"),
                     direction=direction,
                     reason=None if threshold_passed else reason,
                     values={"value": p, "required": need})
        record_stage(diagnostics["events"], stage="expected_value_calculation",
                     passed=bool(ev > 0) if threshold_passed and np.isfinite(ev) else None,
                     symbol=symbol, strategy_id=self.name, engine_id="single_strategy",
                     setup_id=diagnostics.get("setup_id"), direction=direction,
                     reason=(None if threshold_passed and ev > 0 else
                             reason if threshold_passed else "not_evaluated:probability_below_threshold"),
                     values={"expected_value_r": ev if threshold_passed else None,
                             "net_rr": sample["net_rr"],
                             "non_target_r": self.non_target_r})
        diagnostics["primary_rejection_reason"] = reason
        self._store_diagnostic(symbol, diagnostics)
        if not take:
            return TradeSetup(Signal.HOLD)
        sig = Signal.LONG if sample["side"] == 1 else Signal.SHORT
        setup = TradeSetup(sig, sample["entry_ref_1h"], sample["stop"], sample["target"], p, self.name)
        setup.non_target_r = self.non_target_r
        return setup
