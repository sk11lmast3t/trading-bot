"""Offline tests for the durable feedback outbox helper (no network)."""
from __future__ import annotations

import json

import pytest

from core.feedback_outbox import (
    DeliveryNotSent, FeedbackOutbox, _safe_error, make_event_id, migrate_legacy_outbox, read_events,
)

MESSAGE = ("WIN BTC/USDT LONG +1.25R (source trend_sr_prob, setup trend_sr_prob). "
           "Source: n=21, exp=+0.08R, status=prefer, weight=1.08. "
           "No avoid rule for this pattern.")


def test_exact_message_preserved_and_event_id_stable(tmp_path):
    path = tmp_path / "outbox.jsonl"
    box = FeedbackOutbox(path)
    event = box.append("trade-feedback", MESSAGE, created_ts=1700000000.25)
    assert event.text == MESSAGE and event.channel == "trade-feedback"
    assert event.created_ts == 1700000000.25 and event.status == "pending"
    assert event.event_id == make_event_id("trade-feedback", 1700000000.25, MESSAGE)
    assert len(event.event_id) == 64
    # Same identity (even after reload) dedupes without adding a line.
    before = path.read_text(encoding="utf-8").splitlines()
    again = FeedbackOutbox(path).append("trade-feedback", MESSAGE, created_ts=1700000000.25)
    assert again.event_id == event.event_id
    assert path.read_text(encoding="utf-8").splitlines() == before
    assert read_events(path)[event.event_id].text == MESSAGE


def test_delivery_success_and_failure_state_are_durable(tmp_path):
    path = tmp_path / "outbox.jsonl"
    box = FeedbackOutbox(path)
    good = box.append("trade-feedback", MESSAGE, created_ts=10.0)
    bad = box.append("trade-feedback", "LOSS ETH/USDT SHORT -1.00R", created_ts=11.0)
    sent = []
    done = box.deliver(good.event_id, lambda e: sent.append(e.text))
    assert sent == [MESSAGE] and done.status == "delivered" and done.attempts == 1
    assert done.last_error is None

    def failing_sender(_event):
        raise DeliveryNotSent("offline transport rejected before sending")

    failed = box.deliver(bad.event_id, failing_sender)
    assert failed.status == "failed" and failed.attempts == 1
    assert failed.last_error == "DeliveryNotSent"
    assert failed.text == "LOSS ETH/USDT SHORT -1.00R"  # exact text kept
    # Journal is append-only: earlier lines are unchanged, failed event retained.
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6
    assert [json.loads(x)["type"] for x in lines] == [
        "event", "event", "delivery", "delivery", "delivery", "delivery"]
    state = read_events(path)
    assert state[bad.event_id].status == "failed"
    assert [e.event_id for e in box.retryable()] == [bad.event_id]
    failed_again = box.deliver(bad.event_id, lambda e: (_ for _ in ()).throw(TimeoutError()))
    assert failed_again.attempts == 2 and failed_again.status == "delivery_unknown"
    recovered = box.deliver(bad.event_id, lambda e: None)
    assert recovered.status == "delivery_unknown" and recovered.attempts == 2
    assert recovered.text == bad.text


def test_manual_status_and_error_redaction(tmp_path):
    path = tmp_path / "outbox.jsonl"
    box = FeedbackOutbox(path)
    event = box.append("trade-feedback", MESSAGE, created_ts=20.0)
    failed = box.mark_failed(event.event_id, "HTTP 500 https://example.invalid/hook")
    assert failed.last_error == "HTTP 500 <redacted-url>"
    assert _safe_error("x" * 500) == "x" * 200
    done = box.mark_delivered(event.event_id)
    assert done.status == "delivered" and done.attempts == 2
    with pytest.raises(KeyError):
        box.deliver("missing", lambda e: None)
    with pytest.raises(KeyError):
        box.mark_failed("missing", "x")
    assert FeedbackOutbox(tmp_path / "absent.jsonl").retryable() == []


def test_migrate_legacy_outbox_preserves_lines_without_sending(tmp_path):
    legacy = tmp_path / "trade_feedback_outbox.jsonl"
    rows = [
        {"channel": "trade-feedback", "ts": 1700000000.5, "text": MESSAGE},
        {"channel": "research-notes", "ts": 1700000001.5, "text": "other message"},
    ]
    original = "".join(json.dumps(r) + "\n" for r in rows)
    legacy.write_text(original, encoding="utf-8")
    journal = tmp_path / "outbox_journal.jsonl"
    imported = migrate_legacy_outbox(str(legacy), str(journal))
    assert [e.text for e in imported] == [MESSAGE, "other message"]
    assert [e.status for e in imported] == ["legacy_unknown", "legacy_unknown"]
    assert [e.created_ts for e in imported] == [1700000000.5, 1700000001.5]
    assert legacy.read_text(encoding="utf-8") == original      # untouched
    state = FeedbackOutbox(journal).events()
    assert list(state) == [e.event_id for e in imported]
    assert FeedbackOutbox(journal).retryable() == []           # not auto-resent
    assert migrate_legacy_outbox(str(legacy), str(journal)) == imported
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    assert migrate_legacy_outbox(str(empty), str(tmp_path / "new.jsonl")) == []
    assert not (tmp_path / "new.jsonl").exists()
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"channel": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        migrate_legacy_outbox(str(bad), str(tmp_path / "bad_out.jsonl"))
