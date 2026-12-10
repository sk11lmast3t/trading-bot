"""Incremental candle fetch for very long histories on capped exchanges.

The trend_sr_prob strategy needs ~6,100 5m bars. Paging that many candles costs
about 33 requests, and the legacy loop fetches before it checks whether the bar
is new. This keeps the newest `limit` rows per (exchange, symbol, timeframe) in
memory, so after the first full fetch only the newest candles are requested.
Used only when limit >= CACHE_MIN_LIMIT; shorter requests keep the old path.
"""
from __future__ import annotations

import math

CACHE_MIN_LIMIT = 2000


def fetch_candles_cached(cache, ex, symbol, timeframe, limit, cap, pager):
    """`pager(ex, symbol, timeframe, limit, since, cap)` is the exchange's existing
    paged fetch. Returns the newest `limit` rows, sorted, like the full fetch."""
    key = (getattr(ex, "id", ""), symbol, timeframe, int(limit))
    step = int(ex.parse_timeframe(timeframe) * 1000)
    now_ms = int(ex.milliseconds())
    rows = cache.get(key)
    if not rows:
        rows = pager(ex, symbol, timeframe, int(limit), None, cap)
    else:
        since = rows[-1][0]                      # re-fetch the newest row: it may have been in progress
        need = int(math.ceil((now_ms - since) / step)) + 3
        fresh = pager(ex, symbol, timeframe, need, since, cap)
        merged = {row[0]: row for row in rows}
        for row in fresh or []:
            merged[row[0]] = row
        rows = [merged[ts] for ts in sorted(merged)]
    rows = rows[-int(limit):]
    cache[key] = rows
    return rows
