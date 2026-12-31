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

import numpy as np
import pandas as pd

from core.strategies import BaseStrategy, Signal, TradeSetup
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


def latest_setup_sample(df5: pd.DataFrame, params: Params, costs: Costs, *, asof=None):
    """(sample, reason). `sample` is the generate_samples() record for the newest
    completed 1h bar, or None with the reason no setup was produced."""
    idx = pd.DatetimeIndex(df5.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    if len(idx) < MIN_5M_BARS:
        return None, "not_enough_bars"
    t_end = idx[-1] + pd.Timedelta("5min")
    if asof is not None:
        now = pd.Timestamp(asof)
        if now.tzinfo is not None:
            now = now.tz_convert("UTC").tz_localize(None)
        if now < t_end or now - t_end >= pd.Timedelta("10min"):
            return None, "stale_or_forming_data"
    if t_end.minute != 0 or t_end.second != 0:
        return None, "not_hour_boundary"
    base = df5[["open", "high", "low", "close", "volume"]].astype(float).copy()
    base.index = idx
    context = compute_htf_context(
        base, t_end, min_bars={"1h": 500, "4h": 125, "1d": 3})
    if not context.valid:
        return None, "invalid_htf_context"
    samples, _ = generate_samples(
        base, "", params, costs,
        start=t_end, end=t_end + pd.Timedelta("1s"),
        htf_context=context, live_decision=True)
    if not samples:
        return None, "no_setup"
    return samples[0], "setup"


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
        self._short_history_calls = 0
        self.clock = lambda: pd.Timestamp.now(tz="UTC")
        # Optional independent confirmation. The trained model continues to
        # receive its training-time neutral feature until retrained on flow.
        self.flow_provider = flow_provider
        self.last_flow = None

    def analyze_for_symbol(self, df, symbol):
        setup = self.analyze(df)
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
        return TradeSetup(Signal.HOLD)

    def analyze(self, df: pd.DataFrame) -> TradeSetup:
        sample, why = latest_setup_sample(df, self.params, self.costs, asof=self.clock())
        self.last_reason, self.last_p = why, None
        if why == "not_enough_bars":
            if self._short_history_calls % 500 == 0:
                logger.warning("trend_sr_prob: only %d candles, need %d; no signals until the "
                               "exchange returns more history (is the fetch capped?)",
                               len(df), MIN_5M_BARS)
            self._short_history_calls += 1
        if sample is None:
            return TradeSetup(Signal.HOLD)
        p = float(self.model.predict(np.array(sample["features"], float))[0])
        take, _, reason = decide_from_sample(sample, p, self.params, self.non_target_r)
        self.last_reason, self.last_p = reason, p
        if not take:
            return TradeSetup(Signal.HOLD)
        sig = Signal.LONG if sample["side"] == 1 else Signal.SHORT
        setup = TradeSetup(sig, sample["entry_ref_1h"], sample["stop"], sample["target"], p, self.name)
        setup.non_target_r = self.non_target_r
        return setup
