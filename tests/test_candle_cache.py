import math

from core.candle_cache import fetch_candles_cached

STEP = 300_000
CAP = 200


class FakeEx:
    id = "kucoinfutures"

    def __init__(self, start_ms, now_ms):
        self.start, self.now, self.calls = start_ms, now_ms, 0

    def parse_timeframe(self, tf):
        return 300

    def milliseconds(self):
        return self.now

    def fetch_ohlcv(self, symbol, tf, since=None, limit=CAP):
        self.calls += 1
        first = max(since, self.start)
        first += (-(first - self.start)) % STEP
        out, ts = [], first
        while ts <= self.now and len(out) < min(limit, CAP):   # includes the in-progress candle
            out.append([ts, ts / 1e9, ts / 1e9 + 1, ts / 1e9 - 1, ts / 1e9 + 0.5, 10.0])
            ts += STEP
        return out


def pager(ex, symbol, timeframe, limit, since, cap):
    """Mirror of Exchange._fetch_ohlcv_paged (the repo's copy is authoritative)."""
    step = int(ex.parse_timeframe(timeframe) * 1000)
    now_ms = int(ex.milliseconds())
    start = int(since) if since is not None else now_ms - int(limit) * step
    rows, seen = [], set()
    for _ in range(int(math.ceil(limit / cap)) + 2):
        page = ex.fetch_ohlcv(symbol, timeframe, since=start, limit=cap)
        if not page:
            break
        for row in page:
            if row[0] not in seen:
                seen.add(row[0])
                rows.append(row)
        newest = page[-1][0]
        if newest + step >= now_ms:
            break
        start = newest + step
    rows.sort(key=lambda row: row[0])
    return rows[-int(limit):]


def test_incremental_equals_full_fetch_and_is_cheaper():
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % STEP)
    ex = FakeEx(start_ms=t0 - 20000 * STEP, now_ms=t0 + 123_000)
    cache, limit = {}, 6102
    rows = fetch_candles_cached(cache, ex, "BTC/USDT:USDT", "5m", limit, CAP, pager)
    first_calls = ex.calls
    assert first_calls >= 30 and len(rows) == limit
    for k in range(1, 40):
        ex.now = t0 + 123_000 + k * 60_000          # time advances a minute at a time
        before = ex.calls
        got = fetch_candles_cached(cache, ex, "BTC/USDT:USDT", "5m", limit, CAP, pager)
        assert ex.calls - before <= 2
        full = pager(ex, "BTC/USDT:USDT", "5m", limit, None, CAP)
        assert got == full
    ex.now += 3 * 86_400_000                          # a long pause: the gap must be filled
    got = fetch_candles_cached(cache, ex, "BTC/USDT:USDT", "5m", limit, CAP, pager)
    assert got == pager(ex, "BTC/USDT:USDT", "5m", limit, None, CAP)


def test_failure_keeps_the_cache():
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % STEP)
    ex = FakeEx(start_ms=t0 - 9000 * STEP, now_ms=t0)
    cache = {}
    good = fetch_candles_cached(cache, ex, "X", "5m", 2500, CAP, pager)

    def boom(*a, **k):
        raise RuntimeError("network")
    ex.now += 600_000
    try:
        fetch_candles_cached(cache, ex, "X", "5m", 2500, CAP, boom)
    except RuntimeError:
        pass
    assert next(iter(cache.values())) == good
