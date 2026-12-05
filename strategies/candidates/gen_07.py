import numpy as np
import pandas as pd
from core.indicators import Indicators

class Candidate(BaseStrategy):
    lookback_bars = 3000
    
    NR7_WINDOW = 7
    SMA50_PERIOD = 50
    SMA200_PERIOD = 200
    STOP_PCT = 0.02
    TARGET_PCT = 0.05
    
    def analyze(self, df):
        df_1h = df.resample('60min', closed='left', label='left').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        })
        
        bar_counts = df.resample('60min', closed='left', label='left').size()
        complete_hours = bar_counts[bar_counts == 12].index
        df_1h = df_1h.loc[df_1h.index.intersection(complete_hours)]
        
        min_bars = max(self.SMA200_PERIOD, self.NR7_WINDOW + 1) + 2
        if len(df_1h) < min_bars:
            return TradeSetup(Signal.HOLD)
        
        high_1h = df_1h['high']
        low_1h = df_1h['low']
        close_1h = df_1h['close']
        open_1h = df_1h['open']
        
        sma50 = Indicators.sma(close_1h, self.SMA50_PERIOD)
        sma200 = Indicators.sma(close_1h, self.SMA200_PERIOD)
        
        ranges = high_1h - low_1h
        
        i = len(df_1h) - 1
        n = i - 1
        
        if n < self.NR7_WINDOW - 1:
            return TradeSetup(Signal.HOLD)
        
        nr7_range = ranges.iloc[n]
        is_nr7 = True
        for j in range(n - self.NR7_WINDOW + 1, n):
            if ranges.iloc[j] <= nr7_range:
                is_nr7 = False
                break
        
        if not is_nr7:
            return TradeSetup(Signal.HOLD)
        
        close_n = close_1h.iloc[n]
        sma50_n = sma50.iloc[n]
        sma200_n = sma200.iloc[n]
        
        if not (close_n > sma50_n and sma50_n > sma200_n):
            return TradeSetup(Signal.HOLD)
        
        close_i = close_1h.iloc[i]
        open_i = open_1h.iloc[i]
        high_n = high_1h.iloc[n]
        
        if not (close_i > high_n and close_i > open_i):
            return TradeSetup(Signal.HOLD)
        
        signal_bar_end = df_1h.index[i] + pd.Timedelta(hours=1)
        next_5min_idx = df.index.searchsorted(signal_bar_end)
        if next_5min_idx >= len(df):
            return TradeSetup(Signal.HOLD)
        
        entry_price = df.iloc[next_5min_idx]['open']
        stop_loss = entry_price * (1 - self.STOP_PCT)
        take_profit = entry_price * (1 + self.TARGET_PCT)
        
        return TradeSetup(
            Signal.LONG,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=1.0,
            strategy_name="gen_07"
        )
