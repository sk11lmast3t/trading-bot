import numpy as np
import pandas as pd
from core.indicators import Indicators

class Candidate(BaseStrategy):
    lookback_bars = 2000

    ATR_PERIOD = 14
    SWING_WINDOW = 5
    FVG_GAP_MIN_ATR_MULT = 0.25
    SWEEP_DEPTH_MIN_PCT = 0.01
    SWEEP_DEPTH_MAX_PCT = 0.03
    STOP_BUFFER_ATR_MULT = 0.20
    STOP_DIST_MIN_PCT = 0.015
    STOP_DIST_MAX_PCT = 0.025
    TARGET_PCT = 0.05
    MAX_HOLD_BARS = 96

    def analyze(self, df):
        resampler = df.resample('60min', label='left', closed='left')
        bar_counts = resampler.size()
        complete_hour_idx = bar_counts[bar_counts == 12].index
        if len(complete_hour_idx) == 0:
            return TradeSetup(Signal.HOLD)

        df_1h = resampler.agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).loc[complete_hour_idx]

        n = len(df_1h)
        if n < 50:
            return TradeSetup(Signal.HOLD)

        high_s = df_1h['high']
        low_s = df_1h['low']
        close_s = df_1h['close']
        open_s = df_1h['open']

        atr_s = Indicators.atr(high_s, low_s, close_s, self.ATR_PERIOD)
        atr = atr_s.values
        highs = high_s.values
        lows = low_s.values
        closes = close_s.values
        opens = open_s.values

        i = n - 1
        if np.isnan(atr[i]):
            return TradeSetup(Signal.HOLD)

        swing_lows = []
        for j in range(self.SWING_WINDOW, n - self.SWING_WINDOW):
            if np.isnan(atr[j]):
                continue
            lj = lows[j]
            is_swing = True
            for k in range(1, self.SWING_WINDOW + 1):
                if lj >= lows[j - k]:
                    is_swing = False
                    break
            if not is_swing:
                continue
            for k in range(1, self.SWING_WINDOW + 1):
                if lj >= lows[j + k]:
                    is_swing = False
                    break
            if is_swing:
                swing_lows.append(j)

        if not swing_lows:
            return TradeSetup(Signal.HOLD)

        p_idx = -1
        p_price = 0.0
        for idx in range(len(swing_lows) - 1, -1, -1):
            j = swing_lows[idx]
            if j <= i - 6:
                p_idx = j
                p_price = lows[j]
                break
        if p_idx == -1:
            return TradeSetup(Signal.HOLD)

        low_i = lows[i]
        close_i = closes[i]
        if not (low_i < p_price and close_i > p_price):
            return TradeSetup(Signal.HOLD)

        sweep_depth = close_i - low_i
        sweep_min = self.SWEEP_DEPTH_MIN_PCT * close_i
        sweep_max = self.SWEEP_DEPTH_MAX_PCT * close_i
        if not (sweep_min <= sweep_depth <= sweep_max):
            return TradeSetup(Signal.HOLD)

        fvgs = []
        for a in range(n - 2):
            form_idx = a + 2
            if form_idx >= n:
                break
            if np.isnan(atr[form_idx]):
                continue
            if lows[form_idx] > highs[a]:
                gap_height = lows[form_idx] - highs[a]
                if gap_height >= self.FVG_GAP_MIN_ATR_MULT * atr[form_idx]:
                    midpoint = (lows[form_idx] + highs[a]) * 0.5
                    gap_low = highs[a]
                    fvgs.append((a, midpoint, gap_low))

        fvg_ok = False
        for a, G, gap_low in fvgs:
            if a > i - 5:
                continue
            if not (low_i <= G <= close_i):
                continue
            unfilled = True
            for b in range(a + 3, i):
                if lows[b] < gap_low:
                    unfilled = False
                    break
            if unfilled:
                fvg_ok = True
                break

        if not fvg_ok:
            return TradeSetup(Signal.HOLD)

        structural_stop = low_i - self.STOP_BUFFER_ATR_MULT * atr[i]
        E_proxy = close_i
        stop_dist = E_proxy - structural_stop
        stop_dist_min = self.STOP_DIST_MIN_PCT * E_proxy
        stop_dist_max = self.STOP_DIST_MAX_PCT * E_proxy
        if not (stop_dist_min <= stop_dist <= stop_dist_max):
            return TradeSetup(Signal.HOLD)

        target_level = E_proxy * (1.0 + self.TARGET_PCT)

        return TradeSetup(Signal.LONG, E_proxy, structural_stop, target_level, 0.7, "gen_08")
