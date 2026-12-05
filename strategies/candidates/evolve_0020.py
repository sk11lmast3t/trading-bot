import numpy as np
import pandas as pd
from core.indicators import Indicators

class Candidate(BaseStrategy):
    lookback_bars = 1300
    ROC_PERIOD = 24
    ROC_THRESHOLD = 3.5
    EMA_PERIOD = 100
    STOP_PCT = 0.02
    TARGET_PCT = 0.05

    def analyze(self, df):
        df_1h = df.resample('60min', label='left', closed='left').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        })
        count_1h = df.resample('60min', label='left', closed='left').size()
        df_1h = df_1h[count_1h == 12]
        
        if len(df_1h) < self.EMA_PERIOD + self.ROC_PERIOD + 5:
            return TradeSetup(Signal.HOLD)
        
        open_1h = df_1h['open']
        high_1h = df_1h['high']
        low_1h = df_1h['low']
        close_1h = df_1h['close']
        
        ema_100 = Indicators.ema(close_1h, self.EMA_PERIOD)
        
        close_shift_24 = close_1h.shift(self.ROC_PERIOD)
        roc = 100 * (close_1h - close_shift_24) / close_shift_24
        
        i = -1
        
        cond_a = roc.iloc[i] > self.ROC_THRESHOLD
        cond_b = roc.iloc[i-1] <= self.ROC_THRESHOLD
        cond_c = close_1h.iloc[i] > ema_100.iloc[i]
        cond_d = (close_1h.iloc[i] > close_1h.iloc[i-1]) and (close_1h.iloc[i] > open_1h.iloc[i])
        
        if cond_a and cond_b and cond_c and cond_d:
            entry_price = float(close_1h.iloc[i])
            stop_loss = entry_price * (1 - self.STOP_PCT)
            take_profit = entry_price * (1 + self.TARGET_PCT)
            return TradeSetup(Signal.LONG, entry_price, stop_loss, take_profit, 0.8, "evolve_0020")
        
        return TradeSetup(Signal.HOLD)
