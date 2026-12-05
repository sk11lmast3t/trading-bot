import numpy as np
import pandas as pd
from core.indicators import Indicators

class Candidate(BaseStrategy):
    lookback_bars = 4000
    EMA_FAST = 20
    EMA_MID = 50
    EMA_SLOW = 200
    EMA_SLOW_SLOPE_LOOKBACK = 20
    TOUCH_WINDOW = 3
    INTEGRITY_WINDOW = 40
    STOP_PCT = 0.02
    TARGET_PCT = 0.05

    def analyze(self, df):
        df_5m = df.copy()
        df_5m.index = pd.to_datetime(df_5m.index, utc=True)
        hourly = df_5m.resample('60min', label='left', closed='left').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        })
        bar_counts = df_5m.resample('60min', label='left', closed='left').size()
        hourly = hourly[bar_counts == 12].dropna()
        if len(hourly) < self.EMA_SLOW + self.EMA_SLOW_SLOPE_LOOKBACK + self.INTEGRITY_WINDOW + 5:
            return TradeSetup(Signal.HOLD)
        close = hourly['close']
        open_ = hourly['open']
        high = hourly['high']
        low = hourly['low']
        ema20 = Indicators.ema(close, self.EMA_FAST)
        ema50 = Indicators.ema(close, self.EMA_MID)
        ema200 = Indicators.ema(close, self.EMA_SLOW)
        i = len(hourly) - 1
        if close.iloc[i] <= ema200.iloc[i]:
            return TradeSetup(Signal.HOLD)
        if ema200.iloc[i] <= ema200.iloc[i - self.EMA_SLOW_SLOPE_LOOKBACK]:
            return TradeSetup(Signal.HOLD)
        if not (ema50.iloc[i] > ema200.iloc[i] and ema20.iloc[i] > ema50.iloc[i]):
            return TradeSetup(Signal.HOLD)
        touch_min_low = min(low.iloc[i - self.TOUCH_WINDOW + 1 : i + 1])
        if touch_min_low > ema20.iloc[i]:
            return TradeSetup(Signal.HOLD)
        integrity_ok = True
        start_idx = i - self.INTEGRITY_WINDOW
        for j in range(start_idx, i + 1):
            if close.iloc[j] <= ema50.iloc[j]:
                integrity_ok = False
                break
        if not integrity_ok:
            return TradeSetup(Signal.HOLD)
        cond_d = (close.iloc[i] > ema20.iloc[i]) and (close.iloc[i] > open_.iloc[i]) and (close.iloc[i] > close.iloc[i - 1])
        if not cond_d:
            return TradeSetup(Signal.HOLD)
        prev_cond_d = (close.iloc[i - 1] > ema20.iloc[i - 1]) and (close.iloc[i - 1] > open_.iloc[i - 1]) and (close.iloc[i - 1] > close.iloc[i - 2])
        if prev_cond_d:
            return TradeSetup(Signal.HOLD)
        estimated_entry = close.iloc[-1]
        stop_loss = estimated_entry * (1.0 - self.STOP_PCT)
        take_profit = estimated_entry * (1.0 + self.TARGET_PCT)
        return TradeSetup(Signal.LONG, estimated_entry, stop_loss, take_profit, 0.8, "gen_03")
