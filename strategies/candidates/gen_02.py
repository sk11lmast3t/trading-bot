import pandas as pd
from core.indicators import Indicators

class Candidate(BaseStrategy):
    lookback_bars = 2500
    BB_PERIOD = 20
    BB_STD = 2
    SQUEEZE_WINDOW = 125
    SQUEEZE_LOOKBACK = 5
    TREND_LOOKBACK = 24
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
        df_1h = df_1h.dropna()

        min_bars = self.SQUEEZE_WINDOW + self.TREND_LOOKBACK + self.BB_PERIOD
        if len(df_1h) < min_bars:
            return TradeSetup(Signal.HOLD)

        close_1h = df_1h['close']

        mid = close_1h.rolling(self.BB_PERIOD).mean()
        std = close_1h.rolling(self.BB_PERIOD).std(ddof=0)
        ub = mid + self.BB_STD * std
        lb = mid - self.BB_STD * std
        bw = (ub - lb) / mid

        recent_bw = bw.iloc[-self.SQUEEZE_WINDOW:]
        min_bw = recent_bw.min()
        squeeze = (recent_bw.iloc[-self.SQUEEZE_LOOKBACK:] == min_bw).any()

        i = -1
        cond_a = squeeze
        cond_b = (close_1h.iloc[i] > ub.iloc[i]) and (close_1h.iloc[i-1] <= ub.iloc[i-1])
        cond_c = (close_1h.iloc[i] > mid.iloc[i]) and (close_1h.iloc[i] > close_1h.iloc[i - self.TREND_LOOKBACK])

        if cond_a and cond_b and cond_c:
            entry_price = close_1h.iloc[i]
            stop_loss = entry_price * (1 - self.STOP_PCT)
            take_profit = entry_price * (1 + self.TARGET_PCT)
            return TradeSetup(Signal.LONG, entry_price, stop_loss, take_profit, 1.0, "gen_02")

        return TradeSetup(Signal.HOLD)
