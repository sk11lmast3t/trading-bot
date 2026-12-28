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
from core.whale_flow import VolumeShockWhaleProvider, volume_shock_scores


def _score_series(df5: pd.DataFrame, baseline_hours: int, z_min: float, z_cap: float,
                  min_baseline: int) -> pd.Series:
    """Upstream helper backed by the shared complete-hour calculation."""
    return volume_shock_scores(df5, baseline_hours, z_min, z_cap, min_baseline, dropna=False)


class VolumeShockWhaleFlow(WhaleFlow, VolumeShockWhaleProvider):
    def __init__(self, frames: dict, baseline_hours: int = 168, z_min: float = 2.0,
                 z_cap: float = 6.0, min_baseline: int = 48):
        if not (0 < z_min < z_cap):
            raise ValueError("need 0 < z_min < z_cap")
        self._scores = {sym: _score_series(df, baseline_hours, z_min, z_cap, min_baseline)
                        for sym, df in frames.items()}

    def signal(self, symbol, ts):
        try:
            return self.signal_detail(symbol, ts).value
        except (ValueError, TypeError):
            return None
