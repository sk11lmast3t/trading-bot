import os, tempfile
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pytest
import core.state as st

def test_save_at_entry_persists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    st.save_position_at_entry("BTC/USDT","long",1.0,100.0,110.0,95.0,"scalp")
    rows = st.load_open_positions()
    assert len(rows)==1
    assert rows[0]["symbol"]=="BTC/USDT"


def test_paper_state_never_touches_live_database(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(st, "DB_PATH", Path("data") / "paper.db")
    monkeypatch.setattr(st, "_MODE", "paper")
    Path("data").mkdir()
    live_db = Path("data") / "live.db"
    live_db.write_bytes(b"live database sentinel")
    st.set_mode("paper")
    st.save_position_at_entry("BTC/USDT", "long", 1, 100, 110, 95, "test")
    assert (Path("data") / "paper.db").exists()
    assert live_db.read_bytes() == b"live database sentinel"
    assert not (Path("data") / "bot.db").exists()


def test_trade_close_atomically_creates_immutable_snapshot_and_one_review_job(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    st.set_database(Path("data") / "paper.db")
    st.save_position_at_entry("SOL/USDT", "long", 1.0, 100.0, 102.0, 99.0,
                              "liquidity_sweep_reversal@5m", trade_id="trade-001")
    snapshot = {"schema_version": 1, "trade_id": "trade-001", "symbol": "SOL/USDT",
                "analysis_kind": "observed_trade_snapshot_not_causal_explanation"}
    kwargs = dict(strategy="liquidity_sweep_reversal@5m", net_return=-0.01,
                  trade_id="trade-001", review_snapshot=snapshot)
    st.record_trade(-1.0, "SOL/USDT", "time exit", exit_time="2026-12-31T01:00:00",
                    **kwargs)
    # A retry with the same stable identity is idempotent.
    st.record_trade(-1.0, "SOL/USDT", "time exit", exit_time="2026-12-31T01:00:00",
                    **kwargs)

    conn = st._conn()
    try:
        assert conn.execute("SELECT COUNT(*) FROM trades WHERE trade_id='trade-001'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM trade_snapshots WHERE trade_id='trade-001'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM trade_review_jobs WHERE trade_id='trade-001'").fetchone()[0] == 1
        assert conn.execute("SELECT status FROM positions WHERE trade_id='trade-001'").fetchone()[0] == "closed"
        with pytest.raises(Exception, match="immutable"):
            conn.execute("UPDATE trade_snapshots SET snapshot_json='{}' WHERE trade_id='trade-001'")
    finally:
        conn.close()
    assert st.get_trade_snapshot("trade-001") == snapshot
    assert st.list_trade_review_jobs("pending")[0]["trade_id"] == "trade-001"


def test_review_claim_is_single_owner_and_completion_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    st.set_database(Path("data") / "paper.db")
    snapshot = {"trade_id": "trade-002", "symbol": "BTC/USDT"}
    st.record_trade(-0.1, "BTC/USDT", "stop", trade_id="trade-002",
                    review_snapshot=snapshot)

    def claim(worker):
        return st.claim_trade_review("trade-002", worker_id=worker)

    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = list(pool.map(claim, ("review-a", "review-b")))
    winners = [claim for claim in claims if claim is not None]
    assert len(winners) == 1
    report = {"analysis_kind": "observational_hypothesis_not_cause", "facts": ["closed"]}
    st.complete_trade_review("trade-002", report)
    st.complete_trade_review("trade-002", report)
    assert st.list_trade_review_jobs("completed")[0]["attempts"] == 1
    with pytest.raises(ValueError, match="cannot be replaced"):
        st.complete_trade_review("trade-002", {"different": True})


def test_unknown_review_failure_is_not_retried_and_snapshot_mismatch_is_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    st.set_database(Path("data") / "paper.db")
    snapshot = {"trade_id": "trade-003", "symbol": "ETH/USDT"}
    st.record_trade(0.2, "ETH/USDT", "target", trade_id="trade-003",
                    review_snapshot=snapshot)
    with pytest.raises(ValueError, match="different immutable snapshot"):
        st.record_trade(0.2, "ETH/USDT", "target", trade_id="trade-003",
                        review_snapshot={**snapshot, "symbol": "SOL/USDT"})
    assert st.claim_trade_review("trade-003") is not None
    st.fail_trade_review("trade-003", "model timeout", retryable=False)
    assert st.list_trade_review_jobs("analysis_unknown")[0]["attempts"] == 1
    assert st.claim_trade_review("trade-003") is None


def test_expired_review_lease_is_recovered_and_old_worker_is_fenced(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    st.set_database(Path("data") / "paper.db")
    snapshot = {"trade_id": "trade-004", "symbol": "SOL/USDT"}
    st.record_trade(-0.2, "SOL/USDT", "time exit", trade_id="trade-004",
                    review_snapshot=snapshot)
    first = st.claim_trade_review("trade-004", worker_id="old-worker", lease_seconds=10)
    conn = st._conn()
    try:
        conn.execute("UPDATE trade_review_jobs SET lease_until='2000-01-01T00:00:00+00:00' WHERE trade_id='trade-004'")
        conn.commit()
    finally:
        conn.close()
    second = st.claim_trade_review("trade-004", worker_id="new-worker")
    assert first["attempts"] == 1 and second["attempts"] == 2
    with pytest.raises(ValueError, match="no longer owns"):
        st.complete_trade_review("trade-004", {"review": "late"}, worker_id="old-worker")
    st.complete_trade_review("trade-004", {"review": "current"}, worker_id="new-worker")
