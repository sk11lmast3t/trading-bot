import pandas as pd
from core.indicators import Indicators

class Candidate(BaseStrategy):
    lookback_bars = 2000
    STOP_PCT = 0.02
    TARGET_PCT = 0.05
    ATR_PERIOD = 14
    DONCHIAN_PERIOD = 20
    TREND_LOOKBACK = 48
    SMA_PERIOD = 144
    BREAKOUT_THRESHOLD = 0.15

    def analyze(self, df):
        ohlc_dict = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
        df_1h = df.resample('60min', label='left', closed='left').agg(ohlc_dict)
        bar_counts = df.resample('60min', label='left', closed='left').size()
        df_1h = df_1h[bar_counts == 12]

        if len(df_1h) < self.SMA_PERIOD + 10:
            return TradeSetup(Signal.HOLD)

        high = df_1h['high']
        low = df_1h['low']
        close = df_1h['close']

        high20 = high.shift(1).rolling(self.DONCHIAN_PERIOD).max()
        atr = Indicators.atr(high, low, close, self.ATR_PERIOD)
        sma144 = close.shift(1).rolling(self.SMA_PERIOD).mean()

        i = -1

        def isnan(x):
            return x != x

        if (isnan(high20.iloc[i]) or isnan(atr.iloc[i]) or isnan(sma144.iloc[i]) or
            isnan(close.iloc[i - self.TREND_LOOKBACK])):
            return TradeSetup(Signal.HOLD)

        cond_a = close.iloc[i] > high20.iloc[i]
        cond_b = not (close.iloc[i-1] > high20.iloc[i-1])
        cond_c = (close.iloc[i] > close.iloc[i - self.TREND_LOOKBACK]) and (close.iloc[i] > sma144.iloc[i])
        cond_d = (close.iloc[i] - high20.iloc[i]) >= self.BREAKOUT_THRESHOLD * atr.iloc[i]

        if cond_a and cond_b and cond_c and cond_d:
            entry_price = df['close'].iloc[-1]
            stop_loss = entry_price * (1 - self.STOP_PCT)
            take_profit = entry_price * (1 + self.TARGET_PCT)
            return TradeSetup(Signal.LONG, entry_price, stop_loss, take_profit, 0.8, "gen_01")

        return TradeSetup(Signal.HOLD)
