"""Trend-aware support/resistance + win-probability research module.

Research stage, paper/backtest only. This file is ISOLATED: nothing in the bot
imports it, it reads no existing default and changes none, and it never talks
to the network or an exchange.

Pieces
  * trend_memory      per-symbol regime (UP / DOWN / RANGE) with persistence
  * sr zones          swing-pivot clusters plus prior-day high/low, causal
  * LogisticModel     numpy logistic regression -> win probability p
  * size_position     probability-scaled risk with hard caps
  * generate_samples  setups for one symbol with simulated outcomes
  * run_portfolio     time-ordered portfolio simulation with circuit breakers

No-lookahead rules: every feature at 1h bar i uses bars <= i only; pivots are
confirmed k bars late; the trade executes at the next 5m open after bar i
closes, with stop/target levels fixed at the decision. Outcomes (labels) are
only used for fitting on samples that were fully resolved before the test month.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.fills import stop_fill

UP, DOWN, RANGE = 1, -1, 0
FEATURES = (
    "log_touches", "recency", "width_atr", "wick", "body", "log_vol",
    "align_1h", "align_4h", "strength_align", "log_persist", "dist_atr",
    "stop_atr", "target_r", "cost_over_r", "broken", "reserved_neutral",
)
STRATEGY_FEATURE_VERSION = "completed-context-entry-v2"


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Costs:
    fee: float = 0.001          # maker == taker in the evolve runs
    slippage: float = 0.0003

    @property
    def round_trip(self) -> float:
        return 2.0 * (self.fee + self.slippage)


@dataclass(frozen=True)
class Params:
    pivot_k: int = 3
    zone_lookback: int = 500            # 1h bars
    min_touches: float = 2.0
    min_stop_frac: float = 0.006
    max_stop_frac: float = 0.04
    min_net_rr: float = 1.2
    default_target_r: float = 2.5
    max_target_r: float = 5.0
    max_hold_bars_5m: int = 12 * 72     # 72h for the fixed-target variant
    runner_hold_bars_5m: int = 12 * 120
    partial_r: float = 1.5
    partial_frac: float = 0.5
    trail_atr: float = 2.5
    runner_min_strength: float = 0.5
    runner_min_persist: int = 12
    p_min: float = 0.45
    p_counter: float = 0.65
    p_full: float = 0.75
    base_risk: float = 0.0025
    max_risk: float = 0.01              # hard cap per trade
    notional_cap: float = 0.40          # of equity, per position
    total_notional_cap: float = 0.50    # of equity, all open positions
    max_open: int = 3
    daily_loss_halt: float = 0.03
    drawdown_halt: float = 0.10
    min_train_samples: int = 150
    min_confirmation_volume_ratio: float = 1.2


# --------------------------------------------------------------------------
# Bars and indicators
# --------------------------------------------------------------------------
def resample_ohlcv(df5: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Complete, unique UTC-grid bars only. Index is the bar OPEN time."""
    if not isinstance(df5.index, pd.DatetimeIndex):
        raise ValueError("5m candles require a datetime index")
    df5 = df5.copy()
    idx = df5.index
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    idx = idx.as_unit("ns")
    if idx.hasnans or idx.has_duplicates or not idx.is_monotonic_increasing or (idx.asi8 % pd.Timedelta("5min").value != 0).any():
        raise ValueError("Invalid or duplicate 5m candle grid")
    df5.index = idx
    cols = ["open", "high", "low", "close", "volume"]
    values = df5[cols].to_numpy(dtype=float)
    o, h, l, c, v = (values[:, k] for k in range(5))
    if (not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (v < 0).any()
            or (h < np.maximum(o, c)).any() or (l > np.minimum(o, c)).any()):
        raise ValueError("Invalid OHLCV candles")
    r = df5.resample(rule, label="left", closed="left")
    out = r.agg({"open": "first", "high": "max", "low": "min",
                 "close": "last", "volume": "sum"})
    full = int(round(pd.Timedelta(rule) / pd.Timedelta("5min")))
    out = out[r["close"].count() == full]
    return out.dropna()


def wilder_atr(bars: pd.DataFrame, n: int = 14) -> pd.Series:
    prev = bars["close"].shift(1)
    tr = pd.concat([bars["high"] - bars["low"],
                    (bars["high"] - prev).abs(),
                    (bars["low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def trend_memory(bars: pd.DataFrame, fast: int = 24, slow: int = 96,
                 er_window: int = 48, er_min: float = 0.25,
                 confirm: int = 3) -> pd.DataFrame:
    """Regime with hysteresis. All columns at bar i use bars <= i only."""
    close = bars["close"]
    ema_f = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_s = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    net = (close - close.shift(er_window)).abs()
    path = close.diff().abs().rolling(er_window).sum()
    er = (net / path).clip(0.0, 1.0)
    up = (close > ema_s) & (ema_f > ema_s) & (er >= er_min)
    down = (close < ema_s) & (ema_f < ema_s) & (er >= er_min)
    raw = np.where(up, UP, np.where(down, DOWN, RANGE))
    n = len(raw)
    regime = np.zeros(n, dtype=int)
    persist = np.zeros(n, dtype=int)
    cur, start, pend, pend_n = RANGE, 0, None, 0
    for i in range(n):
        r = raw[i]
        if r == cur:
            pend, pend_n = None, 0
        else:
            pend_n = pend_n + 1 if pend == r else 1
            pend = r
            if pend_n >= confirm:
                cur, start, pend, pend_n = r, i, None, 0
        regime[i] = cur
        persist[i] = i - start + 1
    strength = (er / 0.5).clip(0.0, 1.0).fillna(0.0).to_numpy()
    return pd.DataFrame({"regime": regime, "strength": strength,
                         "persist": persist}, index=bars.index)


# --------------------------------------------------------------------------
# Support / resistance zones
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Zone:
    lo: float
    hi: float
    mid: float
    touches: float
    last_idx: int


def _pivots(high: np.ndarray, low: np.ndarray, k: int):
    """Swing pivots. A pivot at j is only known at j+k (confirm index)."""
    n = len(high)
    idx, conf, price = [], [], []
    for j in range(k, n - k):
        window_h = high[j - k:j + k + 1]
        window_l = low[j - k:j + k + 1]
        if high[j] >= window_h.max() and high[j] > high[j - k:j].max():
            idx.append(j); conf.append(j + k); price.append(high[j])
        if low[j] <= window_l.min() and low[j] < low[j - k:j].min():
            idx.append(j); conf.append(j + k); price.append(low[j])
    return (np.array(idx, dtype=int), np.array(conf, dtype=int),
            np.array(price, dtype=float))


def cluster_levels(prices, weights, last_idx, tol, pad):
    """Bound zone width and count temporally independent retests."""
    if len(prices) == 0:
        return []
    order = np.argsort(prices)
    p, w, li = prices[order], weights[order], last_idx[order]
    zones, start = [], 0
    for j in range(1, len(p) + 1):
        if j == len(p) or p[j] - p[start] > tol:
            seg = p[start:j]
            retests = []
            for index in sorted(set(int(v) for v in li[start:j])):
                if not retests or index - retests[-1] >= 3:
                    retests.append(index)
            zones.append(Zone(float(seg.min() - pad), float(seg.max() + pad),
                              float(seg.mean()), float(len(retests)),
                              int(li[start:j].max())))
            start = j
    return zones


def _daily_levels(df5: pd.DataFrame):
    """Completed UTC days: (end_time, high, low)."""
    daily = resample_ohlcv(df5, "1D")
    return (daily.index + pd.Timedelta("1D")).to_numpy(), \
        daily["high"].to_numpy(), daily["low"].to_numpy()


# --------------------------------------------------------------------------
# Probability model
# --------------------------------------------------------------------------
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class LogisticModel:
    """L2-regularised logistic regression (IRLS). Falls back to the base rate
    when there are too few samples or only one class."""

    def __init__(self):
        self.mu = self.sd = self.w = None
        self.base_rate = 0.5
        self.fitted = False

    def fit(self, X, y, l2=1.0, iters=50, min_samples=150):
        X = np.asarray(X, float); y = np.asarray(y, float)
        self.base_rate = float(y.mean()) if len(y) else 0.5
        self.fitted = False
        if len(y) < min_samples or y.min() == y.max():
            return self
        self.mu = X.mean(0)
        self.sd = X.std(0)
        self.sd[self.sd < 1e-9] = 1.0
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        reg = np.eye(Z.shape[1]) * l2
        reg[0, 0] = 0.0
        w = np.zeros(Z.shape[1])
        for _ in range(iters):
            p = _sigmoid(Z @ w)
            g = Z.T @ (p - y) + reg @ w
            h = (Z.T * (p * (1 - p))) @ Z + reg + 1e-6 * np.eye(Z.shape[1])
            step = np.linalg.solve(h, g)
            w -= step
            if np.linalg.norm(step) < 1e-7:
                break
        self.w, self.fitted = w, True
        return self

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        if not self.fitted:
            return np.full(len(X), self.base_rate)
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        return _sigmoid(Z @ self.w)


# --------------------------------------------------------------------------
# Sizing with hard caps
# --------------------------------------------------------------------------
def expected_value(p: float, net_rr: float, non_target_r: float = -1.0) -> float:
    """Expected R using target-first probability and conditional non-target R."""
    return p * net_rr + (1.0 - p) * non_target_r


def non_target_expectation(samples):
    """Estimate the mean realized R of non-target outcomes on training data only."""
    values = [float(s["r_multiple_fixed"]) for s in samples if not s["label"]]
    return float(np.mean(values)) if values and np.isfinite(values).all() else None


def size_position(equity, p, ev, stop_frac, cost_rt, params: Params = Params(),
                  leverage: float = 1.0):
    """Return (notional, risk_fraction). Hard caps always apply: risk per
    trade <= params.max_risk of equity and notional <= notional_cap * leverage
    * equity, whatever p is."""
    if equity <= 0 or ev <= 0 or p < params.p_min or stop_frac <= 0:
        return 0.0, 0.0
    x = min(max((p - params.p_min) / (params.p_full - params.p_min), 0.0), 1.0)
    risk_frac = min(params.base_risk + (params.max_risk - params.base_risk) * x,
                    params.max_risk)
    notional = equity * risk_frac / (stop_frac + cost_rt)
    notional = min(notional, equity * params.notional_cap * leverage)
    return float(notional), float(risk_frac)


# --------------------------------------------------------------------------
# Trade simulation on 5m bars
# --------------------------------------------------------------------------
def _entry_fill(side, ref, costs):
    return ref * (1 + costs.slippage) if side == 1 else ref * (1 - costs.slippage)


def linear_gross_return(side, entry, exit_price) -> float:
    """Gross linear-contract return on entry notional."""
    return side * (exit_price - entry) / entry


def net_return(side, entry_ref, parts, costs: Costs) -> float:
    """Net return as a fraction of entry notional. parts = [(weight, ref_exit,
    reason)], weights sum to 1. Stops use the shared gap-aware fill; TP limits
    fill at the level with no slippage; time exits cross the spread."""
    entry = _entry_fill(side, entry_ref, costs)
    total = -costs.fee
    for w, ref, reason in parts:
        if reason == "TP":
            fill = ref
        elif reason == "STOP":
            fill = ref  # already stop_fill()-adjusted by the simulator
        else:
            fill = ref * (1 - costs.slippage) if side == 1 else ref * (1 + costs.slippage)
        gross = linear_gross_return(side, entry, fill)
        total += w * (gross - costs.fee)
    return total


def _stop_ref(side, level, bar_open, costs):
    return stop_fill("long" if side == 1 else "short", level, bar_open, costs.slippage)


def sim_fixed(side, o, h, l, c, i0, stop, target, max_bars, costs):
    """Stop first when a bar touches both. Returns (exit_idx, parts)."""
    end = min(i0 + max_bars, len(o))
    for k in range(i0, end):
        hit_stop = l[k] <= stop if side == 1 else h[k] >= stop
        if hit_stop:
            return k, [(1.0, _stop_ref(side, stop, o[k], costs), "STOP")]
        hit_tp = h[k] > target if side == 1 else l[k] < target
        if hit_tp:
            return k, [(1.0, target, "TP")]
    k = end - 1
    return k, [(1.0, c[k], "TIME")]


def sim_runner(side, o, h, l, c, i0, stop, entry_ref, risk, atr, params, costs):
    """Partial take-profit at partial_r * R, stop to breakeven, then an ATR
    trail that only ratchets and takes effect from the NEXT bar."""
    end = min(i0 + params.runner_hold_bars_5m, len(o))
    stop_now, remaining, partial_done, peak = stop, 1.0, False, entry_ref
    parts = []
    level = entry_ref + side * params.partial_r * risk
    for k in range(i0, end):
        hit_stop = l[k] <= stop_now if side == 1 else h[k] >= stop_now
        if hit_stop:
            parts.append((remaining, _stop_ref(side, stop_now, o[k], costs), "STOP"))
            return k, parts
        if not partial_done and ((h[k] > level) if side == 1 else (l[k] < level)):
            parts.append((params.partial_frac, level, "TP"))
            remaining -= params.partial_frac
            partial_done = True
            stop_now = max(stop_now, entry_ref) if side == 1 else min(stop_now, entry_ref)
        if partial_done:
            if side == 1:
                peak = max(peak, h[k])
                stop_now = max(stop_now, peak - params.trail_atr * atr)
            else:
                peak = min(peak, l[k])
                stop_now = min(stop_now, peak + params.trail_atr * atr)
    k = end - 1
    parts.append((remaining, c[k], "TIME"))
    return k, parts


# --------------------------------------------------------------------------
# Setup generation for one symbol
# --------------------------------------------------------------------------
def _features(side, z: Zone, i, o_i, h_i, l_i, c_i, vol_ratio, atr, regime1, regime4,
              strength, persist, stop_frac, risk, target_r, cost_rt, broken):
    rng = max(h_i - l_i, 1e-12)
    wick = ((min(o_i, c_i) - l_i) if side == 1 else (h_i - max(o_i, c_i))) / rng
    dist = ((c_i - z.hi) if side == 1 else (z.lo - c_i)) / atr
    align1 = regime1 * side
    return [
        math.log1p(z.touches), math.exp(-(i - z.last_idx) / 200.0),
        (z.hi - z.lo) / atr, wick, abs(c_i - o_i) / rng,
        math.log(min(max(vol_ratio, 0.05), 20.0)),
        align1, regime4 * side, strength * align1,
        math.log1p(min(persist, 300)), dist, risk / atr, target_r,
        cost_rt / stop_frac, float(broken), 0.0,
    ]


def generate_samples(df5: pd.DataFrame, symbol: str, params: Params = Params(),
                     costs: Costs = Costs(), start=None, end=None, warmup_bars: int = 400,
                     htf_context=None, live_decision: bool = False,
                     diagnostics: dict | None = None,
                     allow_countertrend: bool = False):
    """Setups with simulated outcomes. Only 1h bars whose decision time lies in
    [start, end) are returned (earlier bars warm the indicators up).

    ``htf_context`` supplies validated completed 1h/4h/1d frames for the paper
    decision path. ``live_decision`` returns only the current setup features and
    levels; it never fabricates a next candle or simulates future outcomes.
    ``allow_countertrend`` is a research-only comparison switch, refused on
    the live-decision path. The default preserves the existing daily filter.
    """
    if live_decision and allow_countertrend:
        raise ValueError("countertrend bypass is unavailable to live decisions")
    if not isinstance(df5.index, pd.DatetimeIndex):
        raise ValueError("5m candles require a datetime index")
    df5 = df5.copy()
    if df5.index.tz is not None:
        df5.index = df5.index.tz_convert("UTC").tz_localize(None)
    df5.index = df5.index.as_unit("ns")
    if htf_context is not None:
        if not getattr(htf_context, "valid", False):
            raise ValueError("validated HTF context is required")
        frames = htf_context.frames
        if any(tf not in frames or frames[tf].empty for tf in ("1h", "4h", "1d")):
            raise ValueError("validated HTF context is missing a required timeframe")
        bars, bars4, daily = (frames["1h"], frames["4h"], frames["1d"])
    else:
        bars = resample_ohlcv(df5, "1h")
        bars4 = resample_ohlcv(df5, "4h")
        daily = resample_ohlcv(df5, "1D")
    macro = (daily["close"] - daily["close"].rolling(3).mean()).fillna(0)
    daily_ends = (daily.index + pd.Timedelta("1D")).to_numpy()
    tm = trend_memory(bars)
    tm4 = trend_memory(bars4, fast=12, slow=48, er_window=24)
    atr = wilder_atr(bars).to_numpy()
    o, h, l, c, v = (bars[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
    n = len(bars)
    piv_idx, piv_conf, piv_price = _pivots(h, l, params.pivot_k)
    if htf_context is None:
        day_end, day_hi, day_lo = _daily_levels(df5)
    else:
        day_end = (daily.index + pd.Timedelta("1D")).to_numpy()
        day_hi, day_lo = daily["high"].to_numpy(), daily["low"].to_numpy()
    ends = (bars.index + pd.Timedelta("1h")).to_numpy()
    ends4 = (bars4.index + pd.Timedelta("4h")).to_numpy()
    o5, h5, l5, c5 = (df5[k].to_numpy() for k in ("open", "high", "low", "close"))
    t5 = df5.index.to_numpy()
    volume5 = df5["volume"].rolling(20).mean().shift(1).to_numpy()
    vol_mean = pd.Series(v).rolling(20).mean().shift(1).to_numpy()

    counts = {"bars": 0, "invalid_indicator": 0, "bad_range": 0,
              "missing_completed_5m_event": 0, "insufficient_daily_context": 0,
              "no_reaction_candle": 0, "trend_blocked_side": 0,
              "trend_blocked_long": 0, "trend_blocked_short": 0,
              "trend_filter_evaluated": 0, "trend_filter_passed": 0,
              "trend_countertrend_reaction": 0,
              "reaction_long": 0, "reaction_short": 0,
              "daily_macro_up": 0, "daily_macro_down": 0, "daily_macro_flat": 0,
              "regime1_up": 0, "regime1_down": 0, "regime1_range": 0,
              "regime4_up": 0, "regime4_down": 0, "regime4_range": 0,
              "regime_identified": 0, "reaction": 0,
              "liquidity_clusters": 0, "clusters_below_touch_threshold": 0,
              "zone_valid": 0, "zone_valid_bars": 0,
              "zone_detected": 0, "zone_candidate": 0, "trigger_confirmed": 0,
              "sweep_reclaim_confirmed": 0, "breakout_confirmed": 0,
              "sweep_setup": 0, "breakout_setup": 0,
              "trigger_missing": 0, "stop_valid": 0, "no_zone": 0,
              "no_clustered_zone": 0, "zone_not_retested": 0, "stop_too_tight": 0,
              "stop_geometry_evaluated": 0,
              "stop_too_wide": 0, "blocked_by_opposing_zone": 0, "poor_net_rr": 0,
              "opposing_zone_clear": 0, "net_rr_pass": 0,
              "gap_beyond_levels": 0, "no_entry_bar": 0, "candidate_setup": 0}
    samples = []
    start64 = None if start is None else np.datetime64(pd.Timestamp(start))
    end64 = None if end is None else np.datetime64(pd.Timestamp(end))

    last_i = n if live_decision else n - 1
    for i in range(max(warmup_bars, params.pivot_k * 2 + 20), last_i):
        if (start64 is not None and ends[i] < start64) or (end64 is not None and ends[i] >= end64):
            continue
        a = atr[i]
        if not np.isfinite(a) or a <= 0 or not np.isfinite(vol_mean[i]) or vol_mean[i] <= 0:
            counts["invalid_indicator"] += 1
            continue
        counts["bars"] += 1
        counts["regime_identified"] += 1
        rng = h[i] - l[i]
        if rng <= 0:
            counts["bad_range"] += 1
            continue
        last5 = int(np.searchsorted(t5, ends[i], side="left")) - 1
        if last5 < 20 or t5[last5] + np.timedelta64(5, "m") != ends[i]:
            counts["missing_completed_5m_event"] += 1
            continue
        day_idx = int(np.searchsorted(daily_ends, ends[i], side="right")) - 1
        if day_idx < 2:
            counts["insufficient_daily_context"] += 1
            continue
        macro_side = int(np.sign(macro.iloc[day_idx]))
        regime1 = int(tm["regime"].iloc[i])
        j4 = int(np.searchsorted(ends4, ends[i], side="right")) - 1
        regime4 = int(tm4["regime"].iloc[j4]) if j4 >= 0 else RANGE
        counts["daily_macro_up" if macro_side > 0 else
               "daily_macro_down" if macro_side < 0 else "daily_macro_flat"] += 1
        counts["regime1_up" if regime1 > 0 else
               "regime1_down" if regime1 < 0 else "regime1_range"] += 1
        counts["regime4_up" if regime4 > 0 else
               "regime4_down" if regime4 < 0 else "regime4_range"] += 1
        bull = c5[last5] > o5[last5]
        bear = c5[last5] < o5[last5]
        if not (bull or bear):
            counts["no_reaction_candle"] += 1
            continue
        counts["reaction"] += 1
        counts["reaction_long" if bull else "reaction_short"] += 1

        sel = (piv_conf < i) & (piv_idx >= i - params.zone_lookback)
        prices = piv_price[sel]; weights = np.ones(len(prices)); lastx = piv_idx[sel]
        d = np.searchsorted(day_end, ends[i] - np.timedelta64(1, "ns"), side="right") - 1
        if d >= 0:
            day_start_idx = int(np.searchsorted(ends, day_end[d], side="left"))
            prices = np.r_[prices, day_hi[d], day_lo[d]]
            weights = np.r_[weights, 2.0, 2.0]
            lastx = np.r_[lastx, min(day_start_idx, i), min(day_start_idx, i)]
        tol = max(0.4 * a, 0.001 * c[i])
        clusters = cluster_levels(prices, weights, lastx, tol, 0.1 * a)
        counts["liquidity_clusters"] += len(clusters)
        zones = [z for z in clusters if z.touches >= params.min_touches]
        counts["clusters_below_touch_threshold"] += len(clusters) - len(zones)
        counts["zone_valid"] += len(zones)
        counts["zone_valid_bars"] += int(bool(zones))
        if not zones:
            counts["no_zone"] += 1
            counts["no_clustered_zone"] += 1
            continue
        counts["zone_detected"] += 1

        for side, cond in ((1, bull), (-1, bear)):
            if not cond:
                continue
            counts["trend_filter_evaluated"] += 1
            # Count only a directional reaction which is actually eligible to
            # reach this filter. Previously the opposite side was counted on
            # nearly every bar even when no reaction occurred in that direction.
            if macro_side == -side:
                counts["trend_countertrend_reaction"] += 1
                if not allow_countertrend:
                    counts["trend_blocked_side"] += 1
                    counts["trend_blocked_long" if side > 0 else "trend_blocked_short"] += 1
                    continue
            else:
                counts["trend_filter_passed"] += 1
            if side == 1:
                cand = [z for z in zones if l[i] <= z.hi + 0.1 * a and l[i] >= z.lo - a
                        and c[i] >= z.hi and c[i] - z.hi <= 1.5 * a]
                key = lambda z: abs(l[i] - z.mid)
            else:
                cand = [z for z in zones if h[i] >= z.lo - 0.1 * a and h[i] <= z.hi + a
                        and c[i] <= z.lo and z.lo - c[i] <= 1.5 * a]
                key = lambda z: abs(h[i] - z.mid)
            if not cand:
                counts["no_zone"] += 1
                counts["zone_not_retested"] += 1
                continue
            counts["zone_candidate"] += 1
            z = min(cand, key=key)
            # Look for a completed 5m event during the just-closed hour.
            # Its own volume must confirm it, and the reclaim must still hold.
            trigger = None
            sweep_confirmed = False
            breakout_confirmed = False
            for j in range(last5, max(20, last5 - 11) - 1, -1):
                if (not np.isfinite(volume5[j]) or volume5[j] <= 0
                        or df5["volume"].iloc[j] / volume5[j] < params.min_confirmation_volume_ratio):
                    continue
                if side == 1:
                    sweep = l5[j] < z.lo and c5[j] >= z.hi
                    breakout = c5[j - 1] <= z.hi < c5[j]
                    held = c5[last5] >= z.hi
                else:
                    sweep = h5[j] > z.hi and c5[j] <= z.lo
                    breakout = c5[j - 1] >= z.lo > c5[j]
                    held = c5[last5] <= z.lo
                if held and sweep:
                    sweep_confirmed = True
                    if trigger is None:
                        trigger = "sweep"
                if held and breakout:
                    breakout_confirmed = True
                    if trigger is None:
                        trigger = "breakout"
            counts["sweep_reclaim_confirmed"] += int(sweep_confirmed)
            counts["breakout_confirmed"] += int(breakout_confirmed)
            if trigger is None:
                counts["trigger_missing"] += 1
                continue
            counts["trigger_confirmed"] += 1
            counts["sweep_setup" if trigger == "sweep" else "breakout_setup"] += 1
            entry_ref = c[i]
            stop = (min(l[i], z.lo) - 0.25 * a) if side == 1 else (max(h[i], z.hi) + 0.25 * a)
            risk = (entry_ref - stop) * side
            stop_frac = risk / entry_ref
            counts["stop_geometry_evaluated"] += 1
            if stop_frac < params.min_stop_frac:
                counts["stop_too_tight"] += 1; continue
            if stop_frac > params.max_stop_frac:
                counts["stop_too_wide"] += 1; continue
            counts["stop_valid"] += 1
            if side == 1:
                opp = [q for q in zones if q.lo > entry_ref]
                nxt = min(opp, key=lambda q: q.lo).lo if opp else None
            else:
                opp = [q for q in zones if q.hi < entry_ref]
                nxt = max(opp, key=lambda q: q.hi).hi if opp else None
            if nxt is not None and abs(nxt - entry_ref) < 1.5 * risk:
                counts["blocked_by_opposing_zone"] += 1; continue
            counts["opposing_zone_clear"] += 1
            target_r = (abs(nxt - entry_ref) / risk) if nxt is not None else params.default_target_r
            target_r = min(target_r, params.max_target_r)
            target = entry_ref + side * target_r * risk
            reward_frac = target_r * risk / entry_ref
            net_rr = (reward_frac - costs.round_trip) / (stop_frac + costs.round_trip)
            if net_rr < params.min_net_rr:
                counts["poor_net_rr"] += 1; continue
            counts["net_rr_pass"] += 1

            e5 = int(np.searchsorted(t5, ends[i], side="left"))
            if e5 >= len(t5) or t5[e5] != ends[i]:
                if not live_decision:
                    counts["no_entry_bar"] += 1; continue
                e5 = None
            if e5 is not None and ((side == 1 and (o5[e5] <= stop or o5[e5] >= target)) or \
                                   (side == -1 and (o5[e5] >= stop or o5[e5] <= target))):
                counts["gap_beyond_levels"] += 1; continue

            strength = float(tm["strength"].iloc[i])
            persist = int(tm["persist"].iloc[i])
            back = slice(max(0, i - 24), i)
            broken = bool((c[back] < z.lo).any()) if side == 1 else bool((c[back] > z.hi).any())
            feats = _features(side, z, i, o[i], h[i], l[i], c[i], v[i] / vol_mean[i], a,
                              regime1, regime4, strength, persist, stop_frac, risk,
                              target_r, costs.round_trip, broken)

            if live_decision:
                counts["candidate_setup"] += 1
                samples.append({
                    "symbol": symbol, "side": side, "decision_time": pd.Timestamp(ends[i]),
                    "entry_time": pd.Timestamp(ends[i]), "features": feats,
                    "net_rr": net_rr, "stop_frac": stop_frac, "target_r": target_r,
                    "regime1": regime1, "regime4": regime4, "align1": regime1 * side,
                    "strength": strength, "persist": persist, "macro_1d": macro_side,
                    "trigger_5m": trigger, "volume_confirmed": True,
                    "zone_lo": float(z.lo), "zone_hi": float(z.hi),
                    "zone_mid": float(z.mid), "zone_touches": float(z.touches),
                    "entry_ref_1h": float(entry_ref), "entry_open": None,
                    "stop": float(stop), "target": float(target),
                    "htf_context_asof": htf_context.asof.isoformat(),
                })
                continue

            k_fix, parts_fix = sim_fixed(side, o5, h5, l5, c5, e5, stop, target,
                                         params.max_hold_bars_5m, costs)
            ret_fix = net_return(side, o5[e5], parts_fix, costs)
            hit = parts_fix[0][2] == "TP"
            aligned = regime1 * side == 1
            runner_ok = aligned and strength >= params.runner_min_strength \
                and persist >= params.runner_min_persist
            if runner_ok:
                k_run, parts_run = sim_runner(side, o5, h5, l5, c5, e5, stop, entry_ref,
                                              risk, a, params, costs)
                ret_run = net_return(side, o5[e5], parts_run, costs)
            else:
                k_run, parts_run, ret_run = k_fix, parts_fix, ret_fix
            samples.append({
                "symbol": symbol, "side": side, "decision_time": pd.Timestamp(ends[i]),
                "entry_time": pd.Timestamp(t5[e5]),
                # OHLC outcomes are observable only after the exit candle closes.
                "exit_time_fixed": pd.Timestamp(t5[k_fix]) + pd.Timedelta("5min"),
                "exit_time_hybrid": pd.Timestamp(t5[k_run]) + pd.Timedelta("5min"),
                "features": feats, "label": int(hit), "net_rr": net_rr,
                "stop_frac": stop_frac, "target_r": target_r, "regime1": regime1,
                "align1": regime1 * side, "strength": strength, "persist": persist,
                "macro_1d": macro_side, "trigger_5m": trigger,
                "volume_confirmed": True,
                "runner": bool(runner_ok), "ret_fixed": ret_fix, "ret_hybrid": ret_run,
                "reason_fixed": parts_fix[-1][2] if len(parts_fix) == 1 else "MIXED",
                "reasons_hybrid": "/".join(p[2] for p in parts_run),
                "r_multiple_fixed": (ret_fix / (stop_frac + costs.round_trip)),
                "r_multiple_hybrid": (ret_run / (stop_frac + costs.round_trip)),
                # Price-level detail for per-trade logs (research reporting only).
                "e5": int(e5), "k_fixed": int(k_fix), "k_hybrid": int(k_run),
                "entry_ref_1h": float(entry_ref), "entry_open": float(o5[e5]),
                "stop": float(stop), "target": float(target),
                "parts_fixed": [(float(w), float(q), r) for w, q, r in parts_fix],
                "parts_hybrid": [(float(w), float(q), r) for w, q, r in parts_run],
            })
            counts["candidate_setup"] += 1
    if diagnostics is not None:
        diagnostics["generation_counts"] = dict(counts)
        diagnostics["candidate_count"] = len(samples)
    return samples, counts


# --------------------------------------------------------------------------
# Portfolio simulation
# --------------------------------------------------------------------------
def run_portfolio(samples, variant="hybrid", params: Params = Params(),
                  costs: Costs = Costs(), start_equity=100.0, leverage=1.0,
                  mark_frames=None):
    """Time-ordered simulation with open-position marks at decision times.

    Missing marks block new entries. The returned curve records realized
    balances only and cannot establish intrabar drawdown.
    """
    from core.replay_accounting import mark_price_at, risk_observation_times
    exit_key = f"exit_time_{variant}"
    ret_key = f"ret_{variant}"
    events = sorted(samples, key=lambda s: s["entry_time"])
    equity = peak = marked_peak = start_equity
    open_pos, trades, skips = [], [], {}
    halted = False
    day, day_start_equity, day_pnl_halt = None, equity, False
    curve = [(events[0]["entry_time"] if events else None, equity)]

    def close_until(ts):
        nonlocal equity, peak
        for pos in sorted([q for q in open_pos if q[exit_key] <= ts], key=lambda q: q[exit_key]):
            open_pos.remove(pos)
            equity += pos["pnl"]
            peak = max(peak, equity)
            curve.append((pos[exit_key], equity))

    def skip(reason):
        skips[reason] = skips.get(reason, 0) + 1

    previous = events[0]["entry_time"] if events else None
    for s in events:
        now = s["entry_time"]
        observations = risk_observation_times(mark_frames or {},
            [(q["symbol"], q[exit_key]) for q in open_pos], previous, now)
        missing_mark = False
        for observed_at in observations:
            close_until(observed_at)
            marked = equity
            for pos in open_pos:
                mark = mark_price_at((mark_frames or {}).get(pos["symbol"]), observed_at)
                entry = pos.get("entry_open")
                if mark is None or entry is None or entry <= 0:
                    missing_mark = True
                    break
                marked += pos["notional"] * (
                    pos["side"] * (mark - entry) / entry - costs.fee - costs.slippage)
            if missing_mark:
                break
            marked_peak = max(marked_peak, marked)
            if marked <= marked_peak * (1 - params.drawdown_halt):
                halted = True
            observed_day = observed_at.normalize()
            if observed_day != day:
                day, day_start_equity, day_pnl_halt = observed_day, marked, False
            if marked <= day_start_equity * (1 - params.daily_loss_halt):
                day_pnl_halt = True
        previous = now
        if missing_mark:
            skip("unpriced_open_position"); continue
        sizing_equity = min(equity, marked)
        if sizing_equity <= day_start_equity * (1 - params.daily_loss_halt):
            day_pnl_halt = True
        if halted or equity <= peak * (1 - params.drawdown_halt):
            halted = True
            skip("drawdown_halt"); continue
        if day_pnl_halt:
            skip("daily_loss_halt"); continue
        p, ev = s["p"], s["ev"]
        need = params.p_counter if s["align1"] == -1 else params.p_min
        if p < need:
            skip("counter_trend_low_p" if s["align1"] == -1 else "p_below_min"); continue
        if ev <= 0:
            skip("ev_not_positive"); continue
        if len(open_pos) >= params.max_open:
            skip("max_open"); continue
        if any(q["symbol"] == s["symbol"] for q in open_pos):
            skip("symbol_busy"); continue
        notional, risk_frac = size_position(sizing_equity, p, ev, s["stop_frac"], costs.round_trip,
                                            params, leverage)
        if notional <= 0:
            skip("size_zero"); continue
        room = sizing_equity * params.total_notional_cap * leverage - sum(q["notional"] for q in open_pos)
        if room <= 0:
            skip("exposure_cap"); continue
        notional = min(notional, room)
        pos = dict(s)
        pos["notional"] = notional
        pos["risk_frac"] = risk_frac
        pos["pnl"] = notional * s[ret_key]
        open_pos.append(pos)
        trades.append(pos)
    close_until(pd.Timestamp.max)
    return {"trades": trades, "skips": skips, "end_equity": equity, "curve": curve,
            "halted": halted}
