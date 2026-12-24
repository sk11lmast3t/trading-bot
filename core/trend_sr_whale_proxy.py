"""Lookahead-safe volume-shock proxy for the WhaleFlow interface. Research / offline only.

NOT wired into the live bot or the paper engine: nothing in main.py imports this module.
It exists so a SEPARATE model copy can be retrained and evaluated with a non-zero
``whale`` feature (the shipped model was trained with that feature fixed at 0).

Definition (fixed in advance, no tuning):
  * hour bar      : 12 complete 5m bars; incomplete hours are dropped
  * volume z      : (hour volume - mean) / std over the PREVIOUS ``baseline_hours`` complete hours
                    (the current hour is excluded from its own baseline)
  * direction     : sign of the hour's return (last close / first open - 1)
  * score         : direction * clip((z - z_min) / (z_cap - z_min), 0, 1); 0 when z < z_min
  * decision time : the score for the hour that ENDS at ``ts`` is returned for ``ts``;
                    no bar that opens at or after ``ts`` is ever read.
Volume is exchange volume only: this is a crude proxy for large-participant activity, not
wallet or on-chain flow, and nothing here claims it has predictive value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.trend_sr_prob import WhaleFlow


def _score_series(df5: pd.DataFrame, baseline_hours: int, z_min: float, z_cap: float,
                  min_baseline: int) -> pd.Series:
    idx = pd.DatetimeIndex(df5.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    d = df5[["open", "close", "volume"]].astype(float).copy()
    d.index = idx
    d = d[~d.index.duplicated(keep="last")].sort_index()
    grp = d.groupby(d.index.floor("1h"))
    count = grp["volume"].count()
    vol, first_open, last_close = grp["volume"].sum(), grp["open"].first(), grp["close"].last()
    full = count == 12
    vol, first_open, last_close = vol[full], first_open[full], last_close[full]
    roll = vol.rolling(baseline_hours, min_periods=min_baseline)
    mean, std = roll.mean().shift(1), roll.std().shift(1)
    z = (vol - mean) / std.where(std > 0)
    direction = np.sign(last_close / first_open - 1.0)
    strength = ((z - z_min) / (z_cap - z_min)).clip(lower=0.0, upper=1.0)
    score = (direction * strength).where(z.notna())
    score.index = score.index + pd.Timedelta("1h")        # keyed by the hour's END time
    return score


class VolumeShockWhaleFlow(WhaleFlow):
    def __init__(self, frames: dict, baseline_hours: int = 168, z_min: float = 2.0,
                 z_cap: float = 6.0, min_baseline: int = 48):
        if not (0 < z_min < z_cap):
            raise ValueError("need 0 < z_min < z_cap")
        self._scores = {sym: _score_series(df, baseline_hours, z_min, z_cap, min_baseline)
                        for sym, df in frames.items()}

    def signal(self, symbol, ts):
        series = self._scores.get(symbol)
        if series is None:
            return None
        value = series.get(pd.Timestamp(ts))
        if value is None or not np.isfinite(value):
            return None
        return float(value)
