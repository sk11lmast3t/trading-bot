"""KuCoin Futures caps one candle request at 200 rows and returns the OLDEST ones."""
from core.exchange import PaperExchange

STEP = 3_600_000
NOW = 1_800_000_000_000 - (1_800_000_000_000 % STEP)


class CappedFutures:
    id = "kucoinfutures"
    cap = 200

    def __init__(self):
        self.calls = []

    @staticmethod
    def parse_timeframe(timeframe):
        return {"1h": 3600, "4h": 14400}[timeframe]

    def milliseconds(self):
        return NOW + 1_800_000  # 30 minutes into the current hour

    def fetch_ohlcv(self, symbol, timeframe, since=None, limit=None):
        step = self.parse_timeframe(timeframe) * 1000
        self.calls.append((since, limit))
        if since is None:
            since = self.milliseconds() - (limit or 200) * step
        first = since - since % step
        count = min(limit or self.cap, self.cap)
        out = []
        for i in range(count):
            ts = first + i * step
            if ts > self.milliseconds():
                break
            out.append([ts, 1.0, 2.0, 0.5, 1.5, 10.0])
        return out


def paper(ex):
    exchange = PaperExchange.__new__(PaperExchange)
    exchange._current_public = ex
    exchange.config = type("C", (), {"exchange": type("E", (), {"name": "kucoinfutures"})()})()
    return exchange


def test_large_request_returns_newest_candles():
    ex = CappedFutures()
    df = paper(ex).fetch_ohlcv("BTC/USDT:USDT", "1h", 800)
    assert len(df) == 800
    newest_age_ms = ex.milliseconds() - int(df.index[-1].value // 1_000_000)
    assert newest_age_ms < 2 * STEP
    assert df.index.is_monotonic_increasing and not df.index.duplicated().any()
    assert all(limit <= 200 for _, limit in ex.calls)


def test_small_request_is_a_single_call():
    ex = CappedFutures()
    df = paper(ex).fetch_ohlcv("BTC/USDT:USDT", "1h", 150)
    assert len(df) == 150 and len(ex.calls) == 1


def test_other_exchanges_are_untouched():
    ex = CappedFutures()
    ex.id = "kucoin"
    paper(ex).fetch_ohlcv("BTC/USDT", "1h", 800)
    assert ex.calls == [(None, 800)]
