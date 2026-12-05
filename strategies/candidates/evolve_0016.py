import numpy as np
import pandas as pd
from core.indicators import Indicators

class Candidate(BaseStrategy):
    lookback_bars = 4000
    
    EMA_FAST = 20
    EMA_MID = 50
    EMA_SLOW = 200
    EMA_SLOW_LOOKBACK = 20
    TOUCH_WINDOW = 3
    INTEGRITY_WINDOW = 40
    STOP_PCT = 0.02
    TARGET_PCT = 0.05
    TIME_STOP_BARS = 96
    
    def analyze(self, df):
        df_1h = df.resample('1h', closed='left', label='left').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()
        
        min_hourly_bars = (self.EMA_SLOW + self.EMA_SLOW_LOOKBACK + 
                          self.INTEGRITY_WINDOW + self.TOUCH_WINDOW + 5)
        if len(df_1h) < min_hourly_bars:
            return TradeSetup(Signal.HOLD)
        
        close = df_1h['close'].values
        high = df_1h['high'].values
        low = df_1h['low'].values
        open_ = df_1h['open'].values
        
        ema20 = Indicators.ema(close, self.EMA_FAST)
        ema50 = Indicators.ema(close, self.EMA_MID)
        ema200 = Indicators.ema(close, self.EMA_SLOW)
        
        i = -1
        
        if not (close[i] > ema200[i]):
            return TradeSetup(Signal.HOLD)
        if not (ema200[i] > ema200[i - self.EMA_SLOW_LOOKBACK]):
            return TradeSetup(Signal.HOLD)
        if not (ema50[i] > ema200[i] and ema20[i] > ema50[i]):
            return TradeSetup(Signal.HOLD)
        
        touch_low = min(low[i - self.TOUCH_WINDOW + 1:i + 1])
        if not (touch_low <= ema20[i]):
            return TradeSetup(Signal.HOLD)
        
        for j in range(i - self.INTEGRITY_WINDOW + 1, i + 1):
            if not (close[j] > ema50[j]):
                return TradeSetup(Signal.HOLD)
        
        if not (close[i] > ema20[i] and close[i] > open_[i] and close[i] > close[i - 1]):
            return TradeSetup(Signal.HOLD)
        
        if (close[i - 1] > ema20[i - 1] and close[i - 1] > open_[i - 1] and close[i - 1] > close[i - 2]):
            return TradeSetup(Signal.HOLD)
        
        entry_price = close[i]
        stop_loss = entry_price * (1 - self.STOP_PCT)
        take_profit = entry_price * (1 + self.TARGET_PCT)
        
        return TradeSetup(
            Signal.LONG,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=1.0,
            strategy_name="evolve_0016"
        )
