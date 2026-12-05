import pandas as pd
from core.indicators import Indicators

class Candidate(BaseStrategy):
    lookback_bars = 3200
    BB_PERIOD = 20
    BB_STD = 2
    EMA_PERIOD = 200
    EMA_SLOPE_LOOKBACK = 40
    ATR_PERIOD = 14
    STOP_PCT = 0.02
    TARGET_PCT = 0.05
    TIME_STOP_BARS = 60
    MIN_HOURLY_BARS = 250

    def analyze(self, df):
        df_1h = df.resample('60min', closed='left', label='left').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        })
        count_1h = df.resample('60min', closed='left', label='left').size()
        df_1h = df_1h[count_1h == 12]
        
        if len(df_1h) < self.MIN_HOURLY_BARS:
            return TradeSetup(Signal.HOLD, 0.0, 0.0, 0.0, 0.0, "gen_05")
        
        close_1h = df_1h['close']
        open_1h = df_1h['open']
        high_1h = df_1h['high']
        low_1h = df_1h['low']
        
        middle = close_1h.rolling(self.BB_PERIOD).mean()
        band = close_1h.rolling(self.BB_PERIOD).std(ddof=0) * self.BB_STD
        upper = middle + band
        lower = middle - band
        ema200 = Indicators.ema(close_1h, self.EMA_PERIOD)
        atr = Indicators.atr(high_1h, low_1h, close_1h, self.ATR_PERIOD)
        
        i = -1
        i_1 = -2
        i_2 = -3
        
        if len(df_1h) < 3:
            return TradeSetup(Signal.HOLD, 0.0, 0.0, 0.0, 0.0, "gen_05")
        
        close_i = close_1h.iloc[i]
        ema200_i = ema200.iloc[i]
        if len(ema200) <= self.EMA_SLOPE_LOOKBACK:
            return TradeSetup(Signal.HOLD, 0.0, 0.0, 0.0, 0.0, "gen_05")
        ema200_i_40 = ema200.iloc[i - self.EMA_SLOPE_LOOKBACK]
        
        if not (close_i > ema200_i and ema200_i > ema200_i_40):
            return TradeSetup(Signal.HOLD, 0.0, 0.0, 0.0, 0.0, "gen_05")
        
        close_i_1 = close_1h.iloc[i_1]
        lower_i_1 = lower.iloc[i_1]
        if not (close_i_1 <= lower_i_1):
            return TradeSetup(Signal.HOLD, 0.0, 0.0, 0.0, 0.0, "gen_05")
        
        lower_i = lower.iloc[i]
        open_i = open_1h.iloc[i]
        if not (close_i > lower_i and close_i > open_i and close_i > close_i_1):
            return TradeSetup(Signal.HOLD, 0.0, 0.0, 0.0, 0.0, "gen_05")
        
        close_i_2 = close_1h.iloc[i_2]
        open_i_1 = open_1h.iloc[i_1]
        if (close_i_1 > lower_i_1 and close_i_1 > open_i_1 and close_i_1 > close_i_2):
            return TradeSetup(Signal.HOLD, 0.0, 0.0, 0.0, 0.0, "gen_05")
        
        entry_price = float(df['close'].iloc[-1])
        
        stop_loss = entry_price * (1.0 - self.STOP_PCT)
        take_profit = entry_price * (1.0 + self.TARGET_PCT)
        
        return TradeSetup(Signal.LONG, entry_price, stop_loss, take_profit, 0.8, "gen_05")
