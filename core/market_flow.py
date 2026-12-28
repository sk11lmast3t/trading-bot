"""Point-in-time market observations for offline or paper research.

Adapters supply public observations. No exchange or blockchain connection is
made here. A transfer, funding rate or open-interest change is never a side.
"""
from dataclasses import dataclass
from typing import Mapping
import math

import pandas as pd

from core.whale_flow import WhaleFlowProvider, WhaleSignal, _normalize_ts


@dataclass(frozen=True)
class Observation:
    symbol: str
    timestamp: pd.Timestamp
    source: str
    kind: str
    values: Mapping[str, float]
    quality: str
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class FlowSnapshot:
    symbol: str
    asof: pd.Timestamp
    observations: tuple[Observation, ...]
    score: float | None
    reason: str


class MarketFlowProvider(WhaleFlowProvider):
    """Evaluate supplied executed trades and depth, with optional context.

    trades values are buy_usd, sell_usd, largest_trade_usd, period_usd and
    impact_bps. Book values are bid_depth_usd and ask_depth_usd at a common
    configured depth. Other kinds (oi, funding, transfer) are context only.
    Sources must identify their own aggregation windows and depth in limitations.
    """
    name = "public_market_observations"

    def __init__(self, observations=(), *, max_age="5min", min_trade_share=0.01,
                 absolute_threshold_usd=None, max_impact_bps=50):
        self.observations = tuple(observations)
        self.max_age = pd.Timedelta(max_age)
        self.min_trade_share = float(min_trade_share)
        self.absolute_threshold_usd = absolute_threshold_usd
        self.max_impact_bps = float(max_impact_bps)
        if (self.max_age < pd.Timedelta(0) or not 0 < self.min_trade_share <= 1
                or not math.isfinite(self.max_impact_bps) or self.max_impact_bps < 0
                or (absolute_threshold_usd is not None and
                    (not math.isfinite(absolute_threshold_usd) or absolute_threshold_usd <= 0))):
            raise ValueError("invalid flow thresholds")

    def snapshot(self, symbol, ts):
        ts = _normalize_ts(ts)
        latest = {}
        for obs in self.observations:
            stamp = _normalize_ts(obs.timestamp)
            if (obs.symbol != symbol or not obs.source or obs.quality != "observed"
                    or stamp > ts or ts - stamp > self.max_age):
                continue
            if obs.kind not in latest or stamp > _normalize_ts(latest[obs.kind].timestamp):
                latest[obs.kind] = obs
        observations = tuple(latest.values())
        def result(score, reason):
            return FlowSnapshot(symbol, ts, observations, score, reason)
        if "trades" not in latest or "book" not in latest:
            return result(None, "fresh_executions_and_depth_required")
        try:
            trade, book = latest["trades"].values, latest["book"].values
            buy, sell, largest, period, impact, bid, ask = (
                float(v) for v in (trade["buy_usd"], trade["sell_usd"],
                    trade["largest_trade_usd"], trade["period_usd"], trade["impact_bps"],
                    book["bid_depth_usd"], book["ask_depth_usd"]))
            if (not all(math.isfinite(v) and v >= 0 for v in
                        (buy, sell, largest, period, impact, bid, ask))
                    or period <= 0 or bid + ask <= 0 or buy + sell <= 0
                    or largest > buy + sell or buy + sell > period):
                return result(None, "invalid_observations")
            if (largest / period < self.min_trade_share
                    or (self.absolute_threshold_usd is not None
                        and largest < self.absolute_threshold_usd)
                    or impact > self.max_impact_bps):
                return result(None, "size_or_impact_threshold")
            aggressor = (buy - sell) / (buy + sell)
            depth = (bid - ask) / (bid + ask)
            if aggressor * depth <= 0:
                return result(None, "execution_depth_disagreement")
            return result((aggressor + depth) / 2, "inferred_from_executions_and_depth")
        except (KeyError, TypeError, ValueError, OverflowError):
            return result(None, "invalid_observations")

    def signal_detail(self, symbol, ts):
        snap = self.snapshot(symbol, ts)
        sources = ",".join(sorted({obs.source for obs in snap.observations})) or self.name
        return WhaleSignal(symbol, snap.asof, snap.score,
                           "available" if snap.score is not None else "unavailable",
                           sources, snap.reason)
