import json

import pytest

from core import state
from core import trade_review_worker as worker


def test_local_model_endpoint_rejects_remote_or_credential_bearing_urls():
    assert worker.local_ollama_url("http://localhost:11434") == "http://localhost:11434/api/chat"
    for value in ("https://example.com", "http://user:secret@127.0.0.1:11434",
                  "http://127.0.0.1:11434/path", "http://192.168.1.2:11434"):
        with pytest.raises(ValueError, match="local Ollama"):
            worker.local_ollama_url(value)


def test_model_response_schema_is_strict_and_hypothesis_only():
    valid = {"possible_factors": ["recorded RSI was elevated"],
             "unknowns": ["news context unavailable"], "confidence": "low"}
    assert worker._validate_model_content(json.dumps(valid)) == valid
    with pytest.raises(ValueError, match="schema"):
        worker._validate_model_content({**valid, "causal_reason": "invented"})
    with pytest.raises(ValueError, match="confidence"):
        worker._validate_model_content({**valid, "confidence": "certain"})


def test_request_sends_only_whitelisted_snapshot_fields_without_auth_header(monkeypatch):
    captured = {}

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            content = {"possible_factors": [], "unknowns": ["insufficient context"],
                       "confidence": "low"}
            return json.dumps({"message": {"content": json.dumps(content)}}).encode()

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(worker, "urlopen", fake_urlopen)
    snapshot = {"trade_id": "t1", "symbol": "SOL/USDT", "net_pnl": -0.1,
                "api_key": "must-not-be-sent"}
    result = worker.request_local_review(snapshot, model="qwen-local")
    assert result["confidence"] == "low"
    assert captured["request"].full_url == "http://127.0.0.1:11434/api/chat"
    assert captured["request"].get_header("Authorization") is None
    payload = json.loads(captured["request"].data)
    assert "must-not-be-sent" not in payload["messages"][1]["content"]
    assert "api_key" not in payload["messages"][1]["content"]
    assert payload["options"]["temperature"] == 0


def test_worker_processes_one_durable_job_and_persists_traceable_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state.set_database(tmp_path / "data" / "paper.db")
    snapshot = {"schema_version": 1, "trade_id": "paper-trade-1", "symbol": "ETH/USDT",
                "strategy": "breakout_retest_continuation@5m", "direction": "SHORT",
                "net_pnl": 0.2, "exit_reason": "target"}
    state.record_trade(0.2, "ETH/USDT", "target", strategy=snapshot["strategy"],
                       trade_id=snapshot["trade_id"], review_snapshot=snapshot)
    monkeypatch.setattr(worker, "request_local_review", lambda *_args, **_kwargs: {
        "possible_factors": ["recorded setup had a nearby target"],
        "unknowns": ["unrecorded order-book context"], "confidence": "low",
    })

    assert worker.process_one(model="qwen-local", worker_id="unit-test-worker")
    assert not worker.process_one(model="qwen-local", worker_id="unit-test-worker")
    job = state.list_trade_review_jobs("completed")[0]
    report = json.loads(job["report_json"])
    assert job["attempts"] == 1
    assert report["trade_id"] == "paper-trade-1"
    assert report["observed_facts"]["net_pnl"] == 0.2
    assert report["analysis_kind"] == worker.ANALYSIS_KIND
    assert report["limitations"]


def test_worker_cli_selects_explicit_session_database(monkeypatch, tmp_path):
    seen = []
    database = tmp_path / "paper_session.db"
    monkeypatch.setattr(state, "DB_PATH", state.DB_PATH)
    monkeypatch.setenv("PAPER_REVIEW_MODEL", "qwen-test")
    monkeypatch.setattr(worker, "local_ollama_url",
                        lambda value=None: "http://127.0.0.1:11434/api/chat")
    monkeypatch.setattr(worker, "process_one", lambda: seen.append(state.DB_PATH) or False)
    assert worker.main(["--once", "--database", str(database)]) == 0
    assert seen == [database]
