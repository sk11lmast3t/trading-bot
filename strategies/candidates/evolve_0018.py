import numpy as np
import pandas as pd
from core.indicators import Indicators

class Candidate(BaseStrategy):
    lookback_bars = 2000
    ATR_PERIOD = 14
    SWING_WINDOW = 5
    FVG_GAP_MIN_ATR_MULT = 0.25
    SWEEP_DEPTH_MIN = 0.01
    SWEEP_DEPTH_MAX = 0.03
    STOP_BUFFER_ATR_MULT = 0.20
    STOP_DIST_MIN_PCT = 0.015
    STOP_DIST_MAX_PCT = 0.025
    TARGET_PCT = 0.05
    MAX_HOLD_BARS = 96

    def analyze(self, df):
        if len(df) < self.lookback_bars:
            return TradeSetup(Signal.HOLD)

        df_5m = df.copy()
        df_5m.index = pd.to_datetime(df_5m.index, utc=True)
        df_1h = df_5m.resample('60min', closed='left', label='left').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()

        if len(df_1h) < self.ATR_PERIOD + self.SWING_WINDOW * 2 + self.MAX_HOLD_BARS + 10:
            return TradeSetup(Signal.HOLD)

        open_1h = df_1h['open'].values
        high_1h = df_1h['high'].values
        low_1h = df_1h['low'].values
        close_1h = df_1h['close'].values

        atr = self._compute_atr(high_1h, low_1h, close_1h, self.ATR_PERIOD)
        if atr is None or np.isnan(atr[-1]):
            return TradeSetup(Signal.HOLD)

        swing_lows = self._find_swing_lows(low_1h, self.SWING_WINDOW)
        if len(swing_lows) == 0:
            return TradeSetup(Signal.HOLD)

        fvgs = self._find_bullish_fvgs(high_1h, low_1h, atr, self.FVG_GAP_MIN_ATR_MULT)
        if len(fvgs) == 0:
            return TradeSetup(Signal.HOLD)

        i = len(close_1h) - 1
        current_atr = atr[i]

        for p_idx in reversed(swing_lows):
            if p_idx > i - 6:
                continue

            P = low_1h[p_idx]
            if not (low_1h[i] < P < close_1h[i]):
                continue

            sweep_depth = close_1h[i] - low_1h[i]
            close_i = close_1h[i]
            if not (self.SWEEP_DEPTH_MIN * close_i <= sweep_depth <= self.SWEEP_DEPTH_MAX * close_i):
                continue

            fvg_midpoints = []
            for fvg in fvgs:
                a, a2, G = fvg
                if a2 > i - 3:
                    continue
                if not (low_1h[i] <= G <= close_1h[i]):
                    continue
                unfilled = True
                for k in range(a2 + 1, i):
                    if low_1h[k] <= G:
                        unfilled = False
                        break
                if unfilled:
                    fvg_midpoints.append(G)

            if len(fvg_midpoints) == 0:
                continue

            E = open_1h[i + 1] if i + 1 < len(open_1h) else None
            if E is None:
                continue

            structural_stop = low_1h[i] - self.STOP_BUFFER_ATR_MULT * current_atr
            stop_dist = E - structural_stop
            if not (self.STOP_DIST_MIN_PCT * E <= stop_dist <= self.STOP_DIST_MAX_PCT * E):
                continue

            target = E * (1 + self.TARGET_PCT)
            stop_loss = structural_stop

            return TradeSetup(
                Signal.LONG,
                entry_price=float(E),
                stop_loss=float(stop_loss),
                take_profit=float(target),
                confidence=0.8,
                strategy_name="evolve_0018"
            )

        return TradeSetup(Signal.HOLD)

    def _compute_atr(self, high, low, close, period):
        n = len(high)
        if n < period + 1:
            return None
        tr = np.zeros(n)
        tr[0] = high[0] - low[0]
        for i in range(1, n):
            tr[i] = max(
                high[i] - low[i],
                abs(high[i] - close[i-1]),
                abs(low[i] - close[i-1])
            )
        atr = np.zeros(n)
        atr[period-1] = np.mean(tr[:period])
        for i in range(period, n):
            atr[i] = (atr[i-1] * (period - 1) + tr[i]) / period
        return atr

    def _find_swing_lows(self, low, window):
        n = len(low)
        swing_lows = []
        for j in range(window, n - window):
            is_swing = True
            for k in range(1, window + 1):
                if not (low[j] < low[j-k] and low[j] < low[j+k]):
                    is_swing = False
                    break
            if is_swing:
                swing_lows.append(j)
        return swing_lows

    def _find_bullish_fvgs(self, high, low, atr, gap_min_atr_mult):
        n = len(high)
        fvgs = []
        for a in range(n - 2):
            a2 = a + 2
            if low[a2] > high[a]:
                gap_height = low[a2] - high[a]
                if a2 < len(atr) and not np.isnan(atr[a2]):
                    if gap_height >= gap_min_atr_mult * atr[a2]:
                        G = (low[a2] + high[a]) / 2.0
                        fvgs.append((a, a2, G))
        return fvgs
