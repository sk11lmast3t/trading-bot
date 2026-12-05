import numpy as np
import pandas as pd
from core.indicators import Indicators

class Candidate(BaseStrategy):
    lookback_bars = 1600
    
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
        df_1h = df_1h.dropna()
        
        min_hourly_bars = self.EMA_PERIOD + self.ROC_PERIOD + 2
        if len(df_1h) < min_hourly_bars:
            return TradeSetup(Signal.HOLD)
        
        close_1h = df_1h['close']
        open_1h = df_1h['open']
        
        roc = (close_1h - close_1h.shift(self.ROC_PERIOD)) / close_1h.shift(self.ROC_PERIOD) * 100
        ema = Indicators.ema(close_1h, self.EMA_PERIOD)
        
        i = -1
        i_prev = -2
        
        roc_i = roc.iloc[i]
        roc_prev = roc.iloc[i_prev]
        close_i = close_1h.iloc[i]
        close_prev = close_1h.iloc[i_prev]
        open_i = open_1h.iloc[i]
        ema_i = ema.iloc[i]
        
        if pd.isna(roc_i) or pd.isna(roc_prev) or pd.isna(close_i) or pd.isna(close_prev) or pd.isna(open_i) or pd.isna(ema_i):
            return TradeSetup(Signal.HOLD)
        
        cond_a = roc_i > self.ROC_THRESHOLD
        cond_b = roc_prev <= self.ROC_THRESHOLD
        cond_c = close_i > ema_i
        cond_d = (close_i > close_prev) and (close_i > open_i)
        
        if cond_a and cond_b and cond_c and cond_d:
            entry_price = float(close_i)
            stop_loss = entry_price * (1.0 - self.STOP_PCT)
            take_profit = entry_price * (1.0 + self.TARGET_PCT)
            return TradeSetup(Signal.LONG, entry_price, stop_loss, take_profit, 1.0, "evolve_0021")
        
        return TradeSetup(Signal.HOLD)
