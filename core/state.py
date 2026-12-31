import argparse
import json
import hashlib
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path


_MODE = "paper"
DB_PATH = Path("data") / "paper.db"


def _utcnow_naive():
    """UTC wall time in the database's existing naive-UTC format."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def set_mode(mode):
    """Select isolated persistence for a bot mode; honor explicit test overrides."""
    global DB_PATH, _MODE
    mode = str(mode).lower()
    if mode not in ("paper", "live"):
        raise ValueError(f"Unsupported state mode: {mode}")
    if Path(DB_PATH) == Path("data") / f"{_MODE}.db":
        DB_PATH = Path("data") / f"{mode}.db"
    _MODE = mode


def set_database(path):
    """Use an explicit persistence file for an isolated paper session."""
    global DB_PATH
    DB_PATH = Path(path)


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    _init(conn)
    return conn


def _init(conn):
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS positions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol TEXT,
        side TEXT,
        size REAL,
        entry_price REAL,
        tp REAL,
        sl REAL,
        strategy TEXT,
        entry_time TEXT,
        status TEXT,
        leverage REAL NOT NULL DEFAULT 1.0,
        margin REAL NOT NULL DEFAULT 0.0,
        trade_id TEXT
    );
    CREATE TABLE IF NOT EXISTS trades (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        pnl REAL,
        gross_pnl REAL,
        symbol TEXT,
        exit_reason TEXT,
        exit_time TEXT,
        strategy TEXT,
        notional REAL,
        net_return REAL,
        prediction_probability REAL,
        probability_lower_bound REAL,
        break_even_probability REAL,
        expected_value REAL,
        selected_leverage REAL NOT NULL DEFAULT 1.0,
        required_margin REAL,
        funding_cost REAL,
        fees REAL NOT NULL DEFAULT 0.0,
        slippage REAL NOT NULL DEFAULT 0.0,
        oos_validated INTEGER NOT NULL DEFAULT 0,
        trade_id TEXT
    );
    CREATE TABLE IF NOT EXISTS risk_state (
        key TEXT PRIMARY KEY,
        value TEXT
    );
    CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT,
        type TEXT,
        payload TEXT
    );
    CREATE TABLE IF NOT EXISTS trade_snapshots (
        trade_id TEXT PRIMARY KEY,
        snapshot_json TEXT NOT NULL,
        snapshot_sha256 TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS trade_review_jobs (
        trade_id TEXT PRIMARY KEY REFERENCES trade_snapshots(trade_id),
        status TEXT NOT NULL CHECK(status IN ('pending','processing','completed','failed','analysis_unknown')),
        attempts INTEGER NOT NULL DEFAULT 0 CHECK(attempts >= 0),
        worker_id TEXT,
        lease_until TEXT,
        report_json TEXT,
        last_error TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """)
    migrations = {
        "positions": {
            "leverage": "REAL NOT NULL DEFAULT 1.0",
            "margin": "REAL NOT NULL DEFAULT 0.0",
            "trade_id": "TEXT",
        },
        "trades": {
            "strategy": "TEXT", "notional": "REAL", "net_return": "REAL",
            "gross_pnl": "REAL",
            "prediction_probability": "REAL", "probability_lower_bound": "REAL",
            "break_even_probability": "REAL", "expected_value": "REAL",
            "selected_leverage": "REAL NOT NULL DEFAULT 1.0",
            "required_margin": "REAL", "funding_cost": "REAL",
            "fees": "REAL NOT NULL DEFAULT 0.0", "slippage": "REAL NOT NULL DEFAULT 0.0",
            "oos_validated": "INTEGER NOT NULL DEFAULT 0",
            "trade_id": "TEXT",
        },
    }
    for table, columns in migrations.items():
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        for column, declaration in columns.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS trades_trade_id_uq ON trades(trade_id)")
    conn.executescript("""
    CREATE TRIGGER IF NOT EXISTS trade_snapshot_no_update
    BEFORE UPDATE ON trade_snapshots BEGIN
        SELECT RAISE(ABORT, 'trade snapshots are immutable');
    END;
    CREATE TRIGGER IF NOT EXISTS trade_snapshot_no_delete
    BEFORE DELETE ON trade_snapshots BEGIN
        SELECT RAISE(ABORT, 'trade snapshots are immutable');
    END;
    """)
    conn.commit()


def save_position_at_entry(symbol, side, size, entry_price, tp, sl, strategy,
                           entry_time=None, status="open", leverage=1.0, margin=0.0,
                           trade_id=None):
    if entry_time is None:
        entry_time = _utcnow_naive().isoformat()
    conn = _conn()
    try:
        conn.execute(
            "INSERT INTO positions (symbol, side, size, entry_price, tp, sl, strategy, entry_time, status, leverage, margin, trade_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (symbol, side, size, entry_price, tp, sl, strategy, entry_time, status, leverage, margin, trade_id),
        )
        conn.commit()
    finally:
        conn.close()


def close_position(symbol, status="closed"):
    conn = _conn()
    try:
        conn.execute("UPDATE positions SET status=? WHERE symbol=? AND status='open'", (status, symbol))
        conn.commit()
    finally:
        conn.close()


def record_trade(pnl, symbol, exit_reason, exit_time=None, *, strategy="", notional=None,
                 net_return=None, prediction_probability=None,
                 probability_lower_bound=None, break_even_probability=None,
                 expected_value=None, selected_leverage=1.0, required_margin=None,
                 funding_cost=0.0, fees=0.0, slippage=0.0, gross_pnl=None,
                 oos_validated=False, trade_id=None, review_snapshot=None):
    if trade_id is not None and (not isinstance(trade_id, str) or not trade_id.strip()):
        raise ValueError("trade_id must be a non-empty string")
    if review_snapshot is not None:
        if trade_id is None or not isinstance(review_snapshot, dict):
            raise ValueError("a review snapshot requires trade_id and a dictionary")
        if review_snapshot.get("trade_id") != trade_id:
            raise ValueError("review snapshot trade_id does not match trade")
        snapshot_json = json.dumps(review_snapshot, ensure_ascii=False, sort_keys=True,
                                   separators=(",", ":"), allow_nan=False)
        snapshot_hash = hashlib.sha256(snapshot_json.encode("utf-8")).hexdigest()
    else:
        snapshot_json = snapshot_hash = None
    if exit_time is None:
        exit_time = _utcnow_naive().isoformat()
    now = _utcnow_naive().isoformat()
    conn = _conn()
    try:
        conn.execute("BEGIN IMMEDIATE")
        cursor = conn.execute(
            """INSERT INTO trades (
                pnl, gross_pnl, symbol, exit_reason, exit_time, strategy, notional, net_return,
                prediction_probability, probability_lower_bound,
                break_even_probability, expected_value, selected_leverage,
                required_margin, funding_cost, fees, slippage, oos_validated, trade_id
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(trade_id) DO NOTHING""",
            (pnl, gross_pnl, symbol, exit_reason, exit_time, strategy, notional, net_return,
             prediction_probability, probability_lower_bound, break_even_probability,
             expected_value, selected_leverage, required_margin, funding_cost, fees, slippage,
             int(bool(oos_validated)), trade_id),
        )
        if cursor.rowcount == 0 and trade_id is not None:
            existing = conn.execute(
                "SELECT pnl, symbol, exit_reason, strategy FROM trades WHERE trade_id=?",
                (trade_id,),
            ).fetchone()
            if (existing is None or float(existing["pnl"]) != float(pnl) or
                    existing["symbol"] != symbol or existing["exit_reason"] != exit_reason or
                    existing["strategy"] != strategy):
                raise ValueError("trade_id was reused for a different closed trade")
        if review_snapshot is not None:
            conn.execute(
                "INSERT OR IGNORE INTO trade_snapshots (trade_id,snapshot_json,snapshot_sha256,created_at) VALUES (?,?,?,?)",
                (trade_id, snapshot_json, snapshot_hash, now),
            )
            saved = conn.execute(
                "SELECT snapshot_sha256 FROM trade_snapshots WHERE trade_id=?", (trade_id,)
            ).fetchone()
            if saved is None or saved["snapshot_sha256"] != snapshot_hash:
                raise ValueError("trade_id already has a different immutable snapshot")
            conn.execute(
                "INSERT OR IGNORE INTO trade_review_jobs (trade_id,status,created_at,updated_at) VALUES (?,'pending',?,?)",
                (trade_id, now, now),
            )
            conn.execute(
                "UPDATE positions SET status='closed' WHERE symbol=? AND status='open'",
                (symbol,),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_trade_snapshot(trade_id):
    conn = _conn()
    try:
        row = conn.execute(
            "SELECT snapshot_json,snapshot_sha256 FROM trade_snapshots WHERE trade_id=?",
            (trade_id,),
        ).fetchone()
        if row is None:
            return None
        payload = row["snapshot_json"]
        if hashlib.sha256(payload.encode("utf-8")).hexdigest() != row["snapshot_sha256"]:
            raise ValueError("trade snapshot checksum mismatch")
        return json.loads(payload)
    finally:
        conn.close()


def claim_trade_review(trade_id=None, *, worker_id="local-review", lease_seconds=300,
                       max_attempts=3):
    """Atomically claim a pending/retryable job or recover an expired lease."""
    if not isinstance(worker_id, str) or not worker_id.strip():
        raise ValueError("worker_id must be non-empty")
    lease_seconds = float(lease_seconds)
    if not math.isfinite(lease_seconds) or lease_seconds <= 0:
        raise ValueError("lease_seconds must be finite and positive")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    now_dt = datetime.now(timezone.utc)
    now = now_dt.isoformat()
    lease_until = (now_dt + timedelta(seconds=lease_seconds)).isoformat()
    conn = _conn()
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "UPDATE trade_review_jobs SET status='analysis_unknown',last_error='lease expired at attempt limit',updated_at=? WHERE status='processing' AND lease_until <= ? AND attempts >= ?",
            (now, now, max_attempts),
        )
        query = ("SELECT * FROM trade_review_jobs WHERE "
                 "(status='pending' OR (status='failed' AND attempts < ?) "
                 "OR (status='processing' AND lease_until <= ? AND attempts < ?))")
        params = [max_attempts, now, max_attempts]
        if trade_id is not None:
            query += " AND trade_id=?"
            params.append(trade_id)
        query += " ORDER BY created_at,trade_id LIMIT 1"
        row = conn.execute(query, params).fetchone()
        if row is None:
            conn.commit()
            return None
        conn.execute(
            "UPDATE trade_review_jobs SET status='processing',attempts=attempts+1,worker_id=?,lease_until=?,updated_at=? WHERE trade_id=?",
            (worker_id, lease_until, now, row["trade_id"]),
        )
        snap = conn.execute(
            "SELECT snapshot_json,snapshot_sha256 FROM trade_snapshots WHERE trade_id=?",
            (row["trade_id"],),
        ).fetchone()
        conn.commit()
        if snap is None or hashlib.sha256(snap["snapshot_json"].encode()).hexdigest() != snap["snapshot_sha256"]:
            raise ValueError("trade snapshot missing or checksum mismatch")
        return {"trade_id": row["trade_id"], "snapshot": json.loads(snap["snapshot_json"]),
                "snapshot_sha256": snap["snapshot_sha256"], "attempts": row["attempts"] + 1,
                "worker_id": worker_id, "lease_until": lease_until}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def complete_trade_review(trade_id, report, *, worker_id=None):
    """Store one idempotent structured report for an immutable trade snapshot."""
    if not isinstance(report, dict):
        raise ValueError("review report must be a dictionary")
    report_json = json.dumps(report, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
    now = _utcnow_naive().isoformat()
    conn = _conn()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT status,report_json FROM trade_review_jobs WHERE trade_id=?",
                           (trade_id,)).fetchone()
        if row is None:
            raise KeyError(trade_id)
        if row["status"] == "completed":
            if row["report_json"] != report_json:
                raise ValueError("completed review cannot be replaced with a different report")
            conn.commit()
            return
        if row["status"] != "processing":
            raise ValueError("review job is not processing")
        if worker_id is not None:
            owner = conn.execute("SELECT worker_id FROM trade_review_jobs WHERE trade_id=?",
                                 (trade_id,)).fetchone()["worker_id"]
            if owner != worker_id:
                raise ValueError("review worker no longer owns this lease")
        conn.execute(
            "UPDATE trade_review_jobs SET status='completed',report_json=?,last_error=NULL,lease_until=NULL,updated_at=? WHERE trade_id=?",
            (report_json, now, trade_id),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def fail_trade_review(trade_id, error, *, retryable=False, worker_id=None):
    status = "failed" if retryable else "analysis_unknown"
    safe_error = str(error or "")[:240]
    now = _utcnow_naive().isoformat()
    conn = _conn()
    try:
        query = ("UPDATE trade_review_jobs SET status=?,last_error=?,lease_until=NULL,updated_at=? "
                 "WHERE trade_id=? AND status='processing'")
        params = [status, safe_error, now, trade_id]
        if worker_id is not None:
            query += " AND worker_id=?"
            params.append(worker_id)
        cursor = conn.execute(query, params)
        conn.commit()
        if cursor.rowcount == 0:
            raise ValueError("review job was not processing")
    finally:
        conn.close()


def list_trade_review_jobs(status=None):
    conn = _conn()
    try:
        query = "SELECT trade_id,status,attempts,worker_id,lease_until,report_json,last_error,created_at,updated_at FROM trade_review_jobs"
        params = []
        if status is not None:
            query += " WHERE status=?"
            params.append(status)
        query += " ORDER BY created_at,trade_id"
        return [dict(row) for row in conn.execute(query, params).fetchall()]
    finally:
        conn.close()


def record_event(event_type, payload, ts=None):
    """Insert one lifecycle event.

    NOTE: as of this audit the bot does not call this function during normal
    operation, so the ``events`` table stays empty unless a caller or the
    ``stats`` report queries it. It is kept as an explicit, tested API for
    future telemetry rather than being claimed as populated.
    """
    if ts is None:
        ts = _utcnow_naive().isoformat()
    conn = _conn()
    try:
        conn.execute("INSERT INTO events (ts, type, payload) VALUES (?,?,?)", (ts, event_type, payload if isinstance(payload, str) else json.dumps(payload)))
        conn.commit()
    finally:
        conn.close()


def load_open_positions():
    conn = _conn()
    try:
        rows = conn.execute(
            "SELECT * FROM positions WHERE status='open' ORDER BY id ASC"
        ).fetchall()
        # A symbol can accumulate duplicate open rows if a process died between
        # the insert and the close update. The latest row is authoritative, and
        # ordering by id makes the choice deterministic across runs.
        ordered = []
        index = {}
        for row in rows:
            entry = dict(row)
            symbol = entry.get("symbol")
            if not symbol:
                ordered.append(entry)
                continue
            if symbol in index:
                ordered[index[symbol]] = entry
            else:
                index[symbol] = len(ordered)
                ordered.append(entry)
        return ordered
    finally:
        conn.close()


def save_risk_state(key, value):
    """Upsert a key/value risk marker.

    NOTE: currently unused by the bot lifecycle; risk telemetry is persisted
    in the JSON state snapshot. This API is retained for isolated callers and
    is not evidence that the ``risk_state`` table is populated in a session.
    """
    conn = _conn()
    try:
        conn.execute("INSERT INTO risk_state (key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value if isinstance(value, str) else json.dumps(value)))
        conn.commit()
    finally:
        conn.close()


def load_risk_state():
    """Read all ``risk_state`` key/value pairs.

    NOTE: the bot does not currently read this table during recovery; the JSON
    snapshot is authoritative for dynamic position state.
    """
    conn = _conn()
    try:
        rows = conn.execute("SELECT key, value FROM risk_state").fetchall()
        out = {}
        for r in rows:
            try:
                out[r["key"]] = json.loads(r["value"])
            except Exception:
                out[r["key"]] = r["value"]
        return out
    finally:
        conn.close()


def load_strategy_trades(strategy, limit=500, before=None):
    """Load validated completed outcomes, optionally closed strictly before an entry time."""
    conn = _conn()
    try:
        cutoff = before.isoformat() if hasattr(before, "isoformat") else before
        cutoff_sql = " AND exit_time < ?" if cutoff is not None else ""
        rows = conn.execute(
            f"""SELECT id, exit_time, strategy, net_return, prediction_probability,
                      probability_lower_bound, break_even_probability, expected_value,
                      selected_leverage, oos_validated
               FROM trades WHERE strategy=? AND oos_validated=1 AND net_return IS NOT NULL{cutoff_sql}
               ORDER BY id DESC LIMIT ?""",
            ((str(strategy), cutoff, max(1, int(limit))) if cutoff is not None
             else (str(strategy), max(1, int(limit)))),
        ).fetchall()
        return [dict(row) for row in reversed(rows)]
    finally:
        conn.close()


def strategy_performance():
    """Summarize realized paper outcomes by stored strategy@timeframe label."""
    conn = _conn()
    try:
        rows = conn.execute(
            """SELECT strategy, symbol, net_return, pnl, fees, slippage, oos_validated FROM trades
               WHERE strategy IS NOT NULL AND strategy != '' AND net_return IS NOT NULL
               ORDER BY id"""
        ).fetchall()
    finally:
        conn.close()
    grouped = {}
    for row in rows:
        item = grouped.setdefault(row["strategy"], {"returns": [], "oos": 0, "symbols": {}})
        value = float(row["net_return"])
        item["returns"].append(value)
        item["oos"] += int(bool(row["oos_validated"]))
        symbol = item["symbols"].setdefault(row["symbol"], {"returns": [], "oos": 0})
        symbol["returns"].append(value)
        symbol["oos"] += int(bool(row["oos_validated"]))
    result = {}
    for strategy, item in grouped.items():
        returns = item["returns"]
        wins = [value for value in returns if value > 0]
        losses = [-value for value in returns if value < 0]
        equity = peak = 1.0
        max_drawdown = 0.0
        loss_streak = max_loss_streak = 0
        for value in returns:
            equity *= 1.0 + value
            peak = max(peak, equity)
            max_drawdown = max(max_drawdown, (peak - equity) / peak if peak else 0.0)
            loss_streak = loss_streak + 1 if value < 0 else 0
            max_loss_streak = max(max_loss_streak, loss_streak)
        symbol_metrics = {}
        for symbol_name, symbol_stats in item["symbols"].items():
            values = symbol_stats["returns"]
            symbol_metrics[symbol_name] = {
                "completed": len(values), "oos_validated": symbol_stats["oos"],
                "win_rate": sum(v > 0 for v in values) / len(values),
                "net_expectancy": sum(values) / len(values),
            }
        result[strategy] = {
            "completed": len(returns), "oos_validated": item["oos"],
            "win_rate": len(wins) / len(returns) if returns else 0.0,
            "average_win": sum(wins) / len(wins) if wins else 0.0,
            "average_loss": sum(losses) / len(losses) if losses else 0.0,
            "net_expectancy": sum(returns) / len(returns) if returns else 0.0,
            "profit_factor": sum(wins) / sum(losses) if losses else (float("inf") if wins else 0.0),
            "fees": sum(float(row["fees"] or 0) for row in rows if row["strategy"] == strategy),
            "slippage": sum(float(row["slippage"] or 0) for row in rows if row["strategy"] == strategy),
            "max_drawdown": max_drawdown, "max_consecutive_losses": max_loss_streak,
            "wilson_win_rate_lower_bound": __import__(
                "core.adaptive_leverage", fromlist=["wilson_lower_bound"]
            ).wilson_lower_bound(len(wins), len(returns)),
            "symbols": symbol_metrics,
        }
    return result


def report(days=7):
    since = (_utcnow_naive() - timedelta(days=days)).isoformat()
    conn = _conn()
    try:
        events = conn.execute("SELECT COUNT(*) c FROM events WHERE ts>=?", (since,)).fetchone()["c"]
        trades = conn.execute("SELECT COUNT(*) c, COALESCE(SUM(pnl),0) s FROM trades WHERE exit_time>=?", (since,)).fetchone()
        positions = conn.execute("SELECT COUNT(*) c FROM positions WHERE entry_time>=?", (since,)).fetchone()["c"]
        open_pos = conn.execute("SELECT COUNT(*) c FROM positions WHERE status='open'").fetchone()["c"]
        print(f"Last {days} days: events={events} trades={trades['c']} pnl={trades['s']:.4f} positions={positions} open={open_pos}")
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    r = sub.add_parser("report")
    r.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    if args.cmd == "report":
        report(args.days)


if __name__ == "__main__":
    main()
