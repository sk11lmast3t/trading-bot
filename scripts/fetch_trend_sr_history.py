"""Pull KuCoin Futures PUBLIC 5m history into an isolated folder for offline replay.

    python scripts/fetch_trend_sr_history.py --out ~/replay_data --since 2026-06-01 \
        --symbols PEPE/USDT:USDT TAO/USDT:USDT

Public endpoints only: no API key is read or needed. Writes <BASE>_USDT_5m.csv
(timestamp,open,high,low,close,volume; UTC) and resumes/extends an existing file.
Refuses to write inside the live bot's folders or the research data folder.
"""
from __future__ import annotations

import argparse
import ntpath
import os
import sys
import time

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
BAR_MS = 5 * 60 * 1000


def ensure_isolated(path: str, repo: str = REPO) -> str:
    path = os.fspath(path)
    # Network shares and drive-relative paths cannot be reliably bounded by
    # the local repository check. Reject them before resolving any path.
    drive, tail = ntpath.splitdrive(path)
    if path.startswith(("\\\\", "//")) or (drive and (os.name != "nt" or not tail.startswith(("\\", "/")))):
        raise SystemExit("Refusing network, foreign or drive-relative path.")
    real = os.path.normcase(os.path.realpath(os.path.expanduser(path)))
    root = os.path.normcase(os.path.realpath(repo))
    try:
        inside = os.path.commonpath((real, root)) == root
    except ValueError:
        inside = False
    if inside:
        raise SystemExit(f"Refusing to use {path}: use a folder outside the repository.")
    return real


def file_name(symbol: str) -> str:
    name = symbol.split(":")[0].replace("/", "_")
    if not name or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-" for c in name):
        raise ValueError("invalid symbol for output filename")
    return name + "_5m.csv"


def output_file(out: str, symbol: str) -> str:
    """Reject existing symlinks that escape the selected output directory."""
    root = ensure_isolated(out)
    path = os.path.join(root, file_name(symbol))
    if os.path.normcase(os.path.dirname(os.path.realpath(path))) != os.path.normcase(root):
        raise SystemExit("Refusing output outside the selected directory.")
    return path


def fetch_symbol(exchange, symbol: str, since_ms: int, until_ms: int, limit: int = 200,
                 pause: float = 0.0) -> pd.DataFrame:
    rows, cursor = [], since_ms
    while cursor < until_ms:
        batch = exchange.fetch_ohlcv(symbol, "5m", since=cursor, limit=limit)
        batch = [b for b in (batch or []) if b[0] >= cursor]
        if not batch:
            break
        rows += batch
        last = max(b[0] for b in batch)
        if last + BAR_MS <= cursor:
            break
        cursor = last + BAR_MS
        if pause:
            time.sleep(pause)
    df = pd.DataFrame(rows, columns=["ms", "open", "high", "low", "close", "volume"])
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    df["timestamp"] = pd.to_datetime(df["ms"], unit="ms")
    df = df.drop_duplicates("timestamp").sort_values("timestamp")
    return df[COLUMNS]


def update_file(path: str, fresh: pd.DataFrame) -> int:
    if os.path.exists(path):
        old = pd.read_csv(path, parse_dates=["timestamp"])
        fresh = pd.concat([old, fresh]).drop_duplicates("timestamp", keep="last")
    fresh = fresh.sort_values("timestamp")
    tmp = path + ".tmp"
    # Exclusive creation avoids following a pre-existing temporary symlink.
    with open(tmp, "x", encoding="utf-8", newline="") as fh:
        fresh.to_csv(fh, index=False)
    os.replace(tmp, path)
    return len(fresh)


def last_timestamp_ms(path: str):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, usecols=["timestamp"], parse_dates=["timestamp"])
    return None if df.empty else int(df["timestamp"].max().timestamp() * 1000)


def main(argv=None, exchange=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="isolated folder, e.g. ~/replay_data")
    ap.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("--since", required=True, help="UTC date, e.g. 2026-06-01")
    ap.add_argument("--until", help="UTC date (default: now)")
    ap.add_argument("--pause", type=float, default=0.0)
    args = ap.parse_args(argv)
    out = ensure_isolated(args.out)
    paths = [output_file(out, symbol) for symbol in args.symbols]
    os.makedirs(out, exist_ok=True)
    if exchange is None:
        import ccxt
        exchange = ccxt.kucoinfutures({"enableRateLimit": True})
    since = int(pd.Timestamp(args.since).timestamp() * 1000)
    until = int((pd.Timestamp(args.until) if args.until else pd.Timestamp.utcnow().tz_localize(None))
                .timestamp() * 1000)
    for symbol, path in zip(args.symbols, paths):
        resume = last_timestamp_ms(path)
        start = max(since, resume + BAR_MS) if resume is not None else since
        df = fetch_symbol(exchange, symbol, start, until, pause=args.pause)
        total = update_file(path, df) if len(df) or os.path.exists(path) else 0
        print(f"{symbol}: +{len(df)} bars, {total} total -> {path}")


if __name__ == "__main__":
    main()
