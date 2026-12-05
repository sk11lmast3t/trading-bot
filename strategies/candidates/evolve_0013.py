import numpy as np
import pandas as pd
from core.indicators import Indicators

class Candidate(BaseStrategy):
    lookback_bars = 2500
    
    NR7_LOOKBACK = 7
    SMA50_PERIOD = 50
    SMA200_PERIOD = 200
    STOP_PCT = 0.02
    TARGET_PCT = 0.05
    TIME_STOP_BARS = 72
    
    def analyze(self, df):
        df_1h = df.resample('1H', closed='left', label='left').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()
        
        min_bars = self.SMA200_PERIOD + self.NR7_LOOKBACK + 2
        if len(df_1h) < min_bars:
            return TradeSetup(Signal.HOLD)
        
        high = df_1h['high'].values
        low = df_1h['low'].values
        close = df_1h['close'].values
        open_ = df_1h['open'].values
        
        ranges = high - low
        i = len(df_1h) - 1
        n = i - 1
        
        if n < self.NR7_LOOKBACK - 1:
            return TradeSetup(Signal.HOLD)
        
        range_n = ranges[n]
        is_nr7 = True
        for j in range(n - 6, n):
            if ranges[j] <= range_n:
                is_nr7 = False
                break
        
        if not is_nr7:
            return TradeSetup(Signal.HOLD)
        
        close_series = pd.Series(close[:n+1])
        sma50 = close_series.rolling(self.SMA50_PERIOD).mean().iloc[-1]
        sma200 = close_series.rolling(self.SMA200_PERIOD).mean().iloc[-1]
        
        if not (close[n] > sma50 and sma50 > sma200):
            return TradeSetup(Signal.HOLD)
        
        if not (close[i] > high[n] and close[i] > open_[i]):
            return TradeSetup(Signal.HOLD)
        
        entry_price = close[i]
        stop_loss = entry_price * (1 - self.STOP_PCT)
        take_profit = entry_price * (1 + self.TARGET_PCT)
        
        return TradeSetup(Signal.LONG, entry_price, stop_loss, take_profit, 1.0, "NR7_Breakout")
