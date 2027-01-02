"""Run one paper session with automatic local trade reviews and offline Evolve.

The trading process remains the only process that can evaluate or simulate
orders. The review worker reads its isolated SQLite database. Evolve runs only
after the paper process exits and can create research candidates, never deploy
or enable them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sqlite3
import subprocess
import sys
import time
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REVIEW_MODEL = "qwen3.5:2b-hermes-64k"

# Running this file by path sets sys.path[0] to scripts/, not the repository
# root. Keep supervisor imports stable even when its caller's cwd differs.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _bot_args(session_id: str, trailing: list[str]) -> list[str]:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_id):
        raise ValueError("session id may contain only letters, numbers, underscore, and hyphen")
    if any(arg == "--mode" or arg.startswith("--mode=") or
           arg in {"--paper-session-id", "--fresh"} for arg in trailing):
        raise ValueError("mode, session id, and fresh-state options are controlled by this supervisor")
    if not any(arg == "--strategy" or arg.startswith("--strategy=") for arg in trailing):
        raise ValueError("pass an explicit --strategy after --")
    return ["--mode", "paper", *trailing, "--paper-session-id", session_id, "--fresh"]


def _check_ollama(model: str, base_url: str, timeout: float = 5.0) -> None:
    if not model or len(model) > 160:
        raise ValueError("a local review model name is required")
    if base_url.rstrip("/") != "http://127.0.0.1:11434":
        raise ValueError("automatic review requires loopback Ollama at http://127.0.0.1:11434")
    with urlopen(base_url.rstrip("/") + "/api/tags", timeout=timeout) as response:
        if int(getattr(response, "status", 200)) != 200:
            raise RuntimeError("local Ollama model inventory check failed")
        payload = json.loads(response.read(1024 * 1024).decode("utf-8"))
    names = {item.get("name") for item in payload.get("models", []) if isinstance(item, dict)}
    if model not in names and not any(name and name.split(":", 1)[0] == model.split(":", 1)[0]
                                      for name in names):
        raise RuntimeError("configured local review model is not installed in Ollama")


def _strategy_name(trailing: list[str]) -> str | None:
    strategy = None
    for index, arg in enumerate(trailing):
        if arg == "--strategy" and index + 1 < len(trailing):
            strategy = trailing[index + 1]
        elif arg.startswith("--strategy="):
            strategy = arg.split("=", 1)[1]
    return strategy


def _explicit_model_path(trailing: list[str]) -> str | None:
    model_path = None
    for index, arg in enumerate(trailing):
        if arg == "--trend-sr-model-path" and index + 1 < len(trailing):
            model_path = trailing[index + 1]
        elif arg.startswith("--trend-sr-model-path="):
            model_path = arg.split("=", 1)[1]
    return model_path


def _validated_model(path: Path):
    if not path.is_file():
        raise RuntimeError(f"trend_sr_prob model was not found: {path}")
    from core.trend_sr_live import load_model
    model = load_model(str(path))
    source_hashes = (model.meta.get("research_identity") or {}).get("source_sha256") or {}
    if not source_hashes:
        raise RuntimeError("trend_sr_prob model has no source provenance; retrain it from current code")
    for relative, expected in source_hashes.items():
        source = ROOT / relative
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise RuntimeError("trend_sr_prob model source provenance differs from this code; retrain it")
    return model


def _prepare_strategy_model(session_id: str, trailing: list[str], data_dir: Path) -> list[str]:
    strategy = _strategy_name(trailing)
    if "--trend-sr-sizing" in trailing and strategy != "trend_sr_prob":
        raise ValueError("--trend-sr-sizing requires --strategy trend_sr_prob")
    if strategy != "trend_sr_prob":
        return trailing
    raw_path = _explicit_model_path(trailing)
    if raw_path:
        selected = Path(raw_path)
        selected = selected if selected.is_absolute() else ROOT / selected
        _validated_model(selected)
        return trailing
    selected = ROOT / "models" / f"trend_sr_prob_paper_{session_id}.json"
    if selected.exists():
        raise FileExistsError(f"paper-session model already exists: {selected}")
    command = [sys.executable, "-B", "scripts/train_trend_sr_prob.py", "--data",
               str(data_dir), "--out", str(selected)]
    print("Training a session-specific trend_sr_prob model from the SEARCH partition.", flush=True)
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"trend_sr_prob SEARCH training failed with exit code {result.returncode}")
    _validated_model(selected)
    return [*trailing, "--trend-sr-model-path", str(selected)]


def _pending_reviews(database: Path) -> int:
    if not database.is_file():
        return 0
    uri = database.resolve().as_uri() + "?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True, timeout=2.0) as conn:
            tables = {row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            if "trade_review_jobs" not in tables:
                return 0
            return int(conn.execute(
                "SELECT COUNT(*) FROM trade_review_jobs WHERE status IN ('pending','processing')"
            ).fetchone()[0])
    except sqlite3.Error:
        return 0


def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _write_evolve_idea(database: Path, target: Path) -> Path | None:
    """Write a bounded, sanitized outcome note for Evolve's untrusted idea input."""
    if not database.is_file():
        return None
    uri = database.resolve().as_uri() + "?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True, timeout=2.0) as conn:
            conn.row_factory = sqlite3.Row
            tables = {row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"trades", "trade_snapshots", "trade_review_jobs"} <= tables:
                return None
            rows = conn.execute("""
                SELECT t.trade_id,t.pnl,t.gross_pnl,t.symbol,t.exit_reason,t.exit_time,
                       t.strategy,t.notional,t.net_return,t.prediction_probability,
                       t.selected_leverage,t.required_margin,t.funding_cost,t.fees,t.slippage,
                       s.snapshot_json,j.status,j.report_json
                FROM trades t
                LEFT JOIN trade_snapshots s ON s.trade_id=t.trade_id
                LEFT JOIN trade_review_jobs j ON j.trade_id=t.trade_id
                ORDER BY t.exit_time,t.id
            """).fetchall()
    except sqlite3.Error as exc:
        print(f"Evolve session notes unavailable: {type(exc).__name__}", flush=True)
        return None
    if not rows:
        return None

    records = []
    wins = losses = 0
    total_net = 0.0
    for row in rows:
        try:
            pnl = float(row["pnl"])
        except (TypeError, ValueError):
            pnl = None
        if pnl is not None and not math.isfinite(pnl):
            pnl = None
        if pnl is not None:
            wins += int(pnl > 0)
            losses += int(pnl < 0)
            total_net += pnl
        snapshot = {}
        try:
            snapshot = json.loads(row["snapshot_json"] or "{}")
        except (json.JSONDecodeError, TypeError):
            pass
        facts = {key: _json_safe(snapshot.get(key)) for key in (
            "direction", "entry_time", "entry_price", "exit_price", "stop_loss",
            "take_profit", "hold_minutes", "mfe_bps", "mae_bps", "bars_held",
            "r_multiple", "context") if key in snapshot}
        review = {}
        try:
            review = json.loads(row["report_json"] or "{}")
        except (json.JSONDecodeError, TypeError):
            pass
        # Include only validated review fields. They remain hypotheses, not labels.
        if review.get("analysis_kind") == "observational_hypothesis_not_cause":
            review = {key: review.get(key) for key in
                      ("possible_factors", "unknowns", "confidence")}
        else:
            review = {"status": row["status"] or "missing"}
        records.append({
            "trade_id": row["trade_id"], "symbol": row["symbol"],
            "strategy": row["strategy"], "outcome": ("unknown" if pnl is None else
            ("win" if pnl > 0 else ("loss" if pnl < 0 else "flat"))), "net_pnl": pnl,
            "net_return": _json_safe(row["net_return"]), "exit_reason": row["exit_reason"],
            "exit_time": row["exit_time"], "notional": _json_safe(row["notional"]),
            "selected_leverage": _json_safe(row["selected_leverage"]),
            "required_margin": _json_safe(row["required_margin"]), "fees": _json_safe(row["fees"]),
            "slippage": _json_safe(row["slippage"]),
            "funding_cost": _json_safe(row["funding_cost"]),
            "prediction_probability": _json_safe(row["prediction_probability"]),
            "recorded_setup": facts, "review": review,
        })
    header = ("Paper-session observations only. Closed-trade outcomes are not an independent "
              "validation sample. Local-model review text is hypothesis, not cause. Do not use "
              "these notes as probability labels or claims of profitability.\n"
              f"closed_trades={len(records)} wins={wins} losses={losses} "
              f"realized_net_pnl={total_net:.8g}\n")
    selected = []
    used = len(header) + 40  # reserve room for the count line below
    for record in reversed(records):
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if used + len(line) + 1 > 6000:
            break
        selected.append(line)
        used += len(line) + 1
    text = header + "most_recent_trade_records=" + str(len(selected)) + "\n" + "\n".join(
        reversed(selected))
    while len(text) + 1 > 6000 and selected:
        selected.pop(0)
        text = header + "most_recent_trade_records=" + str(len(selected)) + "\n" + "\n".join(
            reversed(selected))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.write("\n")
    return target


def _run_evolve(model: str, base_url: str, data_dir: Path,
                idea_file: Path | None = None) -> int:
    from evolve.report import DEFAULT_TOKEN_BUDGET

    if not data_dir.is_dir():
        print(f"Evolve skipped: research data directory is missing: {data_dir}", flush=True)
        return 2
    env = os.environ.copy()
    env.update({"LLM_API_STYLE": "ollama-native", "LLM_BASE_URL": base_url,
                "LLM_MODEL": model})
    command = [sys.executable, "-B", "-m", "evolve", "cycle", "--max-candidates", "1",
               "--token-budget", str(DEFAULT_TOKEN_BUDGET), "--data", str(data_dir)]
    if idea_file is not None:
        command.extend(("--idea-file", str(idea_file)))
    print("Starting one offline Evolve research cycle after paper session exit.", flush=True)
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


def run_session(session_id: str, trailing: list[str], *, review_model: str,
                ollama_url: str, evolve_after: bool, evolve_data: Path,
                review_drain_seconds: float = 120.0,
                duration_seconds: float = 86400.0) -> int:
    bot_args = _bot_args(session_id, trailing)
    _check_ollama(review_model, ollama_url)
    database = ROOT / "data" / "paper_sessions" / f"paper_{session_id}.db"
    snapshot = ROOT / "data" / "paper_sessions" / f"paper_{session_id}.state.json"
    if database.exists() or snapshot.exists():
        raise FileExistsError("paper session already exists; choose a new session id")
    trailing = _prepare_strategy_model(session_id, trailing, evolve_data)

    env = os.environ.copy()
    env["PAPER_REVIEW_MODEL"] = review_model
    env["PAPER_REVIEW_BASE_URL"] = ollama_url
    bot_command = [sys.executable, "-B", "main.py", *bot_args]
    print("Starting paper bot; local review starts when its isolated session database exists.",
          flush=True)
    bot = subprocess.Popen(bot_command, cwd=ROOT, env=env)
    worker = None
    worker_started = False
    deadline = time.monotonic() + float(duration_seconds)
    try:
        while bot.poll() is None:
            if time.monotonic() >= deadline:
                print("Paper session duration reached; requesting graceful shutdown.", flush=True)
                bot.send_signal(signal.SIGINT)
                break
            if not worker_started and database.is_file():
                worker = subprocess.Popen(
                    [sys.executable, "-B", "-m", "core.trade_review_worker",
                     "--database", str(database), "--poll-seconds", "2"],
                    cwd=ROOT, env=env)
                worker_started = True
                print("Automatic closed-trade review worker started for this paper session.",
                      flush=True)
            elif worker_started and worker is not None and worker.poll() is not None:
                worker = subprocess.Popen(
                    [sys.executable, "-B", "-m", "core.trade_review_worker",
                     "--database", str(database), "--poll-seconds", "2"],
                    cwd=ROOT, env=env)
                print("Automatic review worker restarted after an unexpected exit.", flush=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Stopping paper bot on operator request.", flush=True)
        bot.send_signal(signal.SIGINT)
        bot.wait()
    except Exception:
        if bot.poll() is None:
            bot.send_signal(signal.SIGINT)
            bot.wait()
        raise
    finally:
        if worker is not None and worker.poll() is None:
            deadline = time.monotonic() + max(0.0, float(review_drain_seconds))
            while time.monotonic() < deadline and _pending_reviews(database) > 0:
                time.sleep(1.0)
            remaining = _pending_reviews(database)
            if remaining:
                print(f"Review drain deadline reached with {remaining} jobs still pending; "
                      "their durable state remains available for recovery.", flush=True)
            worker.terminate()
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()

    if bot.poll() is None:
        bot.wait()
    bot_code = int(bot.returncode or 0)
    if evolve_after and bot_code in (0, 130, -signal.SIGINT):
        idea_file = database.parent / f"evolve_idea_{session_id}.txt"
        idea_path = _write_evolve_idea(database, idea_file)
        evolve_code = _run_evolve(review_model, ollama_url, evolve_data, idea_path)
        print(f"Evolve research cycle exit code: {evolve_code}; no candidate was auto-promoted.",
              flush=True)
    return bot_code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Paper-only supervisor: automatic local trade reviews and post-run Evolve")
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--review-model", default=os.environ.get(
        "PAPER_REVIEW_MODEL", DEFAULT_REVIEW_MODEL))
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--no-evolve-after", action="store_true",
                        help="skip the offline candidate research cycle after the paper run")
    parser.add_argument("--evolve-data", default="data_kucoin")
    parser.add_argument("--duration-hours", type=float, default=24.0,
                        help="gracefully stop paper trading after this many hours")
    parser.add_argument("bot_args", nargs=argparse.REMAINDER,
                        help="main.py paper options, after --; pass an explicit --strategy")
    args = parser.parse_args(argv)
    trailing = args.bot_args
    if trailing and trailing[0] == "--":
        trailing = trailing[1:]
    try:
        if not (0 < args.duration_hours <= 24 * 30):
            raise ValueError("duration-hours must be above 0 and at most 720")
        return run_session(args.session_id, trailing, review_model=args.review_model,
                           ollama_url=args.ollama_url,
                           evolve_after=not args.no_evolve_after,
                           evolve_data=(ROOT / args.evolve_data).resolve(),
                           duration_seconds=args.duration_hours * 3600)
    except (ValueError, RuntimeError, FileExistsError, OSError) as exc:
        print(f"Paper supervisor stopped before/after safe setup: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
