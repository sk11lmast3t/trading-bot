import numpy as np
import pandas as pd
import core.indicators as indicators
from core.indicators import Indicators

class Candidate(BaseStrategy):
    lookback_bars = 600
    POLE_LOOKBACK = 10
    POLE_PCT = 0.06
    POLE_ATR_MULT = 2.0
    FLAG_MIN = 3
    FLAG_MAX = 10
    RETRACE_PCT = 0.5
    TIGHTNESS_ATR_MULT = 1.0
    STOP_PCT = 0.02
    TARGET_PCT = 0.05
    ATR_PERIOD = 14

    def analyze(self, df):
        df_1h = df.resample('60min', label='left', closed='left').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        })
        bar_counts = df.resample('60min', label='left', closed='left').size()
        complete_idx = bar_counts[bar_counts == 12].index
        df_1h = df_1h.loc[complete_idx]

        if len(df_1h) < 40:
            return TradeSetup(Signal.HOLD)

        atr = Indicators.atr(df_1h['high'], df_1h['low'], df_1h['close'], self.ATR_PERIOD)

        i = len(df_1h) - 1
        if i < 1:
            return TradeSetup(Signal.HOLD)

        open_1h = df_1h['open']
        high_1h = df_1h['high']
        low_1h = df_1h['low']
        close_1h = df_1h['close']

        signal_found = False
        flag_high_val = None

        for F in range(self.FLAG_MIN, self.FLAG_MAX + 1):
            p = i - 1 - F
            if p < self.ATR_PERIOD:
                continue

            if close_1h.iloc[p] - close_1h.iloc[p - self.POLE_LOOKBACK] < self.POLE_PCT * close_1h.iloc[p - self.POLE_LOOKBACK]:
                continue

            if close_1h.iloc[p] != close_1h.iloc[p - self.POLE_LOOKBACK:p + 1].max():
                continue

            if high_1h.iloc[p] - low_1h.iloc[p - self.POLE_LOOKBACK] < self.POLE_ATR_MULT * atr.iloc[p]:
                continue

            flag_start = p + 1
            flag_end = i - 1

            min_low = low_1h.iloc[flag_start:flag_end + 1].min()
            retrace_level = self.RETRACE_PCT * (high_1h.iloc[p] + low_1h.iloc[p - self.POLE_LOOKBACK])
            if min_low < retrace_level:
                continue

            tight_ok = True
            for j in range(flag_start, flag_end + 1):
                if high_1h.iloc[j] - low_1h.iloc[j] > self.TIGHTNESS_ATR_MULT * atr.iloc[j]:
                    tight_ok = False
                    break
            if not tight_ok:
                continue

            max_high = high_1h.iloc[flag_start:flag_end + 1].max()
            if max_high >= high_1h.iloc[p]:
                continue

            flag_high_val = max_high

            if close_1h.iloc[i] <= flag_high_val:
                continue
            if close_1h.iloc[i] <= open_1h.iloc[i]:
                continue
            if close_1h.iloc[i] <= close_1h.iloc[i - 1]:
                continue

            signal_found = True
            break

        if signal_found:
            next_hour_ts = df_1h.index[i] + pd.Timedelta(hours=1)
            if next_hour_ts in df.index:
                entry_price = float(df.loc[next_hour_ts, 'open'])
            else:
                return TradeSetup(Signal.HOLD)

            stop_price = entry_price * (1 - self.STOP_PCT)
            target_price = entry_price * (1 + self.TARGET_PCT)
            return TradeSetup(Signal.LONG, entry_price, stop_price, target_price, 1.0, "gen_06")

        return TradeSetup(Signal.HOLD)
