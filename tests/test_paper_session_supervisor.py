from __future__ import annotations

import json
import sqlite3
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import paper_session_supervisor as supervisor


def test_supervisor_script_can_import_project_modules_from_other_cwd(tmp_path):
    script = Path(supervisor.__file__).resolve()
    code = ("import runpy; runpy.run_path(" + repr(str(script)) + "); "
            "from core.trend_sr_live import load_model; print('IMPORT_OK')")
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path,
                            text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "IMPORT_OK" in result.stdout


def test_bot_args_force_paper_and_unique_fresh_session():
    args = supervisor._bot_args(
        "paper_run_1", ["--exchange", "kucoinfutures", "--strategy", "ema_rsi_atr"])
    assert args == ["--mode", "paper", "--exchange", "kucoinfutures",
                    "--strategy", "ema_rsi_atr", "--paper-session-id", "paper_run_1", "--fresh"]


@pytest.mark.parametrize("session_id", ["../escape", "with space", "", "x" * 65])
def test_bot_args_reject_invalid_session_id(session_id):
    with pytest.raises(ValueError, match="session id"):
        supervisor._bot_args(session_id, ["--strategy", "ema_rsi_atr"])


@pytest.mark.parametrize("args", [
    ["--mode", "live", "--strategy", "ema_rsi_atr"],
    ["--mode=paper", "--strategy", "ema_rsi_atr"],
    ["--fresh", "--strategy", "ema_rsi_atr"],
    ["--strategy", "ema_rsi_atr", "--paper-session-id", "other"],
    ["--exchange", "kucoinfutures"],
])
def test_bot_args_reject_override_or_missing_strategy(args):
    with pytest.raises(ValueError):
        supervisor._bot_args("run_1", args)


def test_ollama_check_accepts_installed_local_model(monkeypatch):
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, _limit):
            return json.dumps({"models": [{"name": "qwen3.5:2b-hermes-64k"}]}).encode()

    monkeypatch.setattr(supervisor, "urlopen", lambda *args, **kwargs: Response())
    supervisor._check_ollama("qwen3.5:2b-hermes-64k", "http://127.0.0.1:11434")


def test_ollama_check_refuses_remote_endpoint():
    with pytest.raises(ValueError, match="loopback"):
        supervisor._check_ollama("qwen-test", "http://example.com:11434")


def test_probability_strategy_without_default_model_trains_or_refuses(monkeypatch, tmp_path):
    monkeypatch.setattr(supervisor, "ROOT", tmp_path)
    monkeypatch.setattr(supervisor.subprocess, "run",
                        lambda *args, **kwargs: type("Result", (), {"returncode": 1})())
    with pytest.raises(RuntimeError, match="SEARCH training failed"):
        supervisor._prepare_strategy_model(
            "run_1", ["--strategy", "trend_sr_prob", "--trend-sr-sizing"], tmp_path / "data")


def test_mtf_fixed_score_does_not_require_probability_model(monkeypatch, tmp_path):
    monkeypatch.setattr(supervisor, "ROOT", tmp_path)
    args = ["--strategy", "mtf_30m_trend_15m_setup_5m_entry"]
    assert supervisor._prepare_strategy_model("run_1", args, tmp_path / "data") == args


def test_probability_strategy_accepts_explicit_model_path(monkeypatch, tmp_path):
    model = tmp_path / "provided_model.json"
    model.write_text("{}", encoding="utf-8")
    root = tmp_path / "repo"
    (root / "core").mkdir(parents=True)
    source = root / "core" / "x.py"
    source.write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(supervisor, "ROOT", root)
    from core import trend_sr_live
    expected = supervisor.hashlib.sha256(source.read_bytes()).hexdigest()
    fake = type("Model", (), {"meta": {"research_identity": {
        "source_sha256": {"core/x.py": expected}}}})()
    monkeypatch.setattr(trend_sr_live, "load_model", lambda path: fake)
    args = [
        "--strategy", "trend_sr_prob", "--trend-sr-sizing",
        "--trend-sr-model-path", str(model)]
    assert supervisor._prepare_strategy_model("run_1", args, tmp_path / "data") == args


def test_supervisor_trains_session_specific_search_model(monkeypatch, tmp_path):
    root = tmp_path / "repo"
    (root / "models").mkdir(parents=True)
    (root / "core").mkdir()
    source = root / "core" / "x.py"
    source.write_text("x = 2\n", encoding="utf-8")
    expected = supervisor.hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(supervisor, "ROOT", root)
    from core import trend_sr_live
    monkeypatch.setattr(trend_sr_live, "load_model", lambda path: type("Model", (), {
        "meta": {"research_identity": {"source_sha256": {"core/x.py": expected}}}})())
    seen = []

    def train(command, **kwargs):
        seen.append((command, kwargs))
        Path(command[command.index("--out") + 1]).write_text("{}", encoding="utf-8")
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(supervisor.subprocess, "run", train)
    args = ["--strategy", "trend_sr_prob", "--trend-sr-sizing"]
    prepared = supervisor._prepare_strategy_model("run_7", args, tmp_path / "data")
    assert prepared[-2] == "--trend-sr-model-path"
    assert prepared[-1].endswith("trend_sr_prob_paper_run_7.json")
    assert seen[0][0][2:4] == ["scripts/train_trend_sr_prob.py", "--data"]


def test_pending_reviews_uses_read_only_database(tmp_path):
    database = tmp_path / "session.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE trade_review_jobs (status TEXT)")
        connection.executemany("INSERT INTO trade_review_jobs VALUES (?)",
                               [("pending",), ("processing",), ("completed",)])
    assert supervisor._pending_reviews(database) == 2


def test_missing_review_database_has_no_pending_jobs(tmp_path):
    assert supervisor._pending_reviews(tmp_path / "missing.db") == 0


def test_evolve_launch_is_local_offline_cycle_only(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(supervisor.subprocess, "run",
                        lambda command, **kwargs: calls.append((command, kwargs)) or
                        type("Result", (), {"returncode": 0})())
    assert supervisor._run_evolve("qwen-local", "http://127.0.0.1:11434", tmp_path) == 0
    command, options = calls[0]
    assert command[2:5] == ["-m", "evolve", "cycle"]
    assert "promote" not in command
    assert command[command.index("--token-budget") + 1] == "12000"
    assert options["env"]["LLM_API_STYLE"] == "ollama-native"
    assert options["env"]["LLM_BASE_URL"] == "http://127.0.0.1:11434"
    assert options["env"]["LLM_MODEL"] == "qwen-local"


def test_evolve_idea_contains_real_outcome_and_hypothesis_as_untrusted_text(tmp_path):
    database = tmp_path / "session.db"
    with sqlite3.connect(database) as connection:
        connection.executescript("""
            CREATE TABLE trades (
                id INTEGER PRIMARY KEY, trade_id TEXT, pnl REAL, gross_pnl REAL,
                symbol TEXT, exit_reason TEXT, exit_time TEXT, strategy TEXT,
                notional REAL, net_return REAL, prediction_probability REAL,
                selected_leverage REAL, required_margin REAL, funding_cost REAL,
                fees REAL, slippage REAL);
            CREATE TABLE trade_snapshots (trade_id TEXT PRIMARY KEY, snapshot_json TEXT);
            CREATE TABLE trade_review_jobs (trade_id TEXT PRIMARY KEY, status TEXT,
                report_json TEXT);
        """)
        connection.execute("INSERT INTO trades VALUES (1,'t1',-2,-1,'BTC/USDT:USDT',"
                           "'stop','2027-01-01T00:00:00Z','mtf',40,-0.02,0.7,1,40,0,0.1,0.1)")
        connection.execute("INSERT INTO trade_snapshots VALUES (?,?)", (
            "t1", json.dumps({"direction": "LONG", "hold_minutes": 15,
                              "api_key": "must-not-be-included"})))
        connection.execute("INSERT INTO trade_review_jobs VALUES (?,?,?)", (
            "t1", "completed", json.dumps({
                "analysis_kind": "observational_hypothesis_not_cause",
                "possible_factors": ["stop distance was narrow"],
                "unknowns": ["news unavailable"], "confidence": "low",
                "api_key": "must-not-be-included"})))
    target = tmp_path / "evolve_idea.txt"
    result = supervisor._write_evolve_idea(database, target)
    text = result.read_text(encoding="utf-8")
    assert "closed_trades=1 wins=0 losses=1 realized_net_pnl=-2" in text
    assert "stop distance was narrow" in text
    assert "must-not-be-included" not in text
    assert "not an independent validation sample" in text
    assert len(text) <= 5999
