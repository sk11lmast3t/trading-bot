"""Live (paper) wrapper for core/trend_sr_prob.py: one decision per completed 1h bar.

PAPER RESEARCH ONLY. Selected with `--strategy trend_sr_prob`; no other run loads
this file. It reuses generate_samples() unchanged, so a live decision is built by
the same code as the backtest. To make the newest completed 1h bar visible to
that function (it needs the following 5m bar to exist), twelve flat synthetic 5m
bars at the last close are appended. They sit AFTER the decision bar, and every
feature uses bars up to the decision bar only (tests/test_trend_sr_live.py
checks this against the backtest bar by bar).

Needs a saved model: models/trend_sr_prob_model.json, written by
scripts/train_trend_sr_prob.py from the SEARCH partition only. If the file is
missing or does not match FEATURES, construction fails and nothing trades.

Run with --timeframe 5m and --hold-minutes 4320 (72h, the backtest's max hold),
otherwise the engine's default 30-minute time exit applies. The whale feature is
always neutral here: analyze(df) has no symbol, and no whale data is wired in.
"""
from __future__ import annotations

import json
import logging
import os

import numpy as np
import pandas as pd

from core.strategies import BaseStrategy, Signal, TradeSetup
from core.trend_sr_prob import (
    FEATURES, Costs, LogisticModel, NeutralWhaleFlow, Params, expected_value, generate_samples,
)

logger = logging.getLogger(__name__)

MIN_5M_BARS = 6000                       # 500 hourly bars = the zone lookback
DEFAULT_MODEL_PATH = os.path.join("models", "trend_sr_prob_model.json")


def save_model(model: LogisticModel, path: str, meta: dict | None = None) -> None:
    payload = {
        "features": list(FEATURES), "fitted": bool(model.fitted),
        "base_rate": float(model.base_rate),
        "mu": None if model.mu is None else [float(x) for x in model.mu],
        "sd": None if model.sd is None else [float(x) for x in model.sd],
        "w": None if model.w is None else [float(x) for x in model.w],
        "meta": meta or {},
    }
    with open(path, "x", encoding="utf-8") as fh:        # refuses to overwrite
        json.dump(payload, fh, indent=2)


def load_model(path: str) -> LogisticModel:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if list(data.get("features", [])) != list(FEATURES):
        raise ValueError("model file features do not match core.trend_sr_prob.FEATURES")
    model = LogisticModel()
    model.base_rate = float(data["base_rate"])
    model.fitted = bool(data["fitted"])
    if model.fitted:
        model.mu = np.array(data["mu"], float)
        model.sd = np.array(data["sd"], float)
        model.w = np.array(data["w"], float)
        if not (len(model.mu) == len(model.sd) == len(FEATURES) and len(model.w) == len(FEATURES) + 1):
            raise ValueError("model file has the wrong dimensions")
    return model


def latest_setup_sample(df5: pd.DataFrame, params: Params, costs: Costs, whale=None):
    """(sample, reason). `sample` is the generate_samples() record for the newest
    completed 1h bar, or None with the reason no setup was produced."""
    idx = pd.DatetimeIndex(df5.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    if len(idx) < MIN_5M_BARS:
        return None, "not_enough_bars"
    t_end = idx[-1] + pd.Timedelta("5min")
    if t_end.minute != 0 or t_end.second != 0:
        return None, "not_hour_boundary"
    base = df5[["open", "high", "low", "close", "volume"]].astype(float).copy()
    base.index = idx
    base = base[~base.index.duplicated(keep="last")].sort_index()
    last = float(base["close"].iloc[-1])
    synth = pd.DataFrame(
        {"open": last, "high": last, "low": last, "close": last, "volume": 0.0},
        index=pd.date_range(t_end, periods=12, freq="5min"))
    ext = pd.concat([base, synth])
    samples, _ = generate_samples(ext, "", params, costs, whale or NeutralWhaleFlow(),
                                  start=t_end, end=t_end + pd.Timedelta("1s"))
    if not samples:
        return None, "no_setup"
    return samples[0], "setup"


def decide_from_sample(sample: dict, p: float, params: Params):
    """Same gates as run_portfolio: probability floor (higher against the trend)
    and positive expected value. Returns (take, ev, reason)."""
    need = params.p_counter if sample["align1"] == -1 else params.p_min
    if p < need:
        return False, 0.0, "counter_trend_low_p" if sample["align1"] == -1 else "p_below_min"
    ev = expected_value(p, sample["net_rr"])
    if ev <= 0:
        return False, ev, "ev_not_positive"
    return True, ev, "take"


class TrendSrProbStrategy(BaseStrategy):
    lookback_bars = MIN_5M_BARS + 100

    def __init__(self, config, model_path: str | None = None):
        super().__init__(config)
        if getattr(config, "mode", "paper") != "paper":
            raise ValueError("trend_sr_prob is paper-only")
        self.name = "trend_sr_prob"
        self.params, self.costs = Params(), Costs()
        self.model = load_model(model_path or DEFAULT_MODEL_PATH)
        self.last_reason = ""
        self.last_p = None
        self._short_history_calls = 0

    def analyze(self, df: pd.DataFrame) -> TradeSetup:
        sample, why = latest_setup_sample(df, self.params, self.costs)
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
        take, _, reason = decide_from_sample(sample, p, self.params)
        self.last_reason, self.last_p = reason, p
        if not take:
            return TradeSetup(Signal.HOLD)
        sig = Signal.LONG if sample["side"] == 1 else Signal.SHORT
        return TradeSetup(sig, sample["entry_ref_1h"], sample["stop"], sample["target"],
                          p, self.name)
