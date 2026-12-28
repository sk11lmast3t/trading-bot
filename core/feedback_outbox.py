"""Offline append-only feedback journal. No transport is provided here.

A process lock covers state inspection, the injected sender and persistence.
An interrupted in-flight attempt or an unclassified sender error is unknown
and is never retried automatically. Only a sender explicitly raising
DeliveryNotSent certifies that retry is safe. Receiver-side idempotency is
required for exactly-once visible delivery. A durable in-flight record prevents
automatic resends after a crash, including after a successful send whose
acknowledgement could not be persisted.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
import re
import tempfile
import time

STATUSES = ("pending", "in_flight", "delivered", "failed", "delivery_unknown", "legacy_unknown")
RETRYABLE_STATUSES = ("pending", "failed")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)


class DeliveryNotSent(Exception):
    """Sender guarantees that no request was accepted or could have been accepted."""


@dataclass(frozen=True)
class FeedbackEvent:
    event_id: str
    channel: str
    text: str
    created_ts: float
    status: str = "pending"
    attempts: int = 0
    updated_ts: float | None = None
    last_error: str | None = None


def _timestamp(value):
    try:
        finite = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError("timestamp must be a finite number")
    return value


def make_event_id(channel, created_ts, text):
    ts = _timestamp(created_ts)
    # Preserve the original ID convention for ordinary floating-point timestamps.
    canonical_ts = ts if isinstance(ts, int) and abs(ts) > 2 ** 53 else float(ts)
    payload = json.dumps({"channel": str(channel), "ts": canonical_ts, "text": str(text)},
                         sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _safe_error(value):
    return _URL_RE.sub("<redacted-url>", str(value or "").strip())[:200]


@contextmanager
def _journal_lock(path):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    # The lock file is stable across journal replacement and is never removed.
    with open(path + ".lock", "a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0, os.SEEK_END)
            if lock.tell() == 0:
                lock.write(b"\0")
                lock.flush()
            while True:
                try:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _line(record):
    return json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"


def _append_line(path, record):
    with open(path, "a", encoding="utf-8", newline="") as fh:
        fh.write(_line(record))
        fh.flush()
        os.fsync(fh.fileno())


def read_events(path):
    """Fail closed on malformed journals. Preserve the file for manual recovery."""
    events = {}
    if not os.path.exists(path):
        return events
    with open(path, encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                eid = record["event_id"]
                if not isinstance(eid, str) or not eid:
                    raise ValueError("invalid event ID")
                if record["type"] == "event":
                    event = FeedbackEvent(eid, record["channel"], record["text"],
                                          _timestamp(record["created_ts"]))
                    if not isinstance(event.channel, str) or not isinstance(event.text, str):
                        raise ValueError("invalid message")
                    if eid in events:
                        old = events[eid]
                        if (old.channel, old.text, old.created_ts) != (event.channel, event.text, event.created_ts):
                            raise ValueError("conflicting event ID")
                    else:
                        events[eid] = event
                elif record["type"] == "delivery":
                    current = events[eid]
                    status = record["status"]
                    attempts = record["attempts"]
                    if status not in STATUSES or type(attempts) is not int or attempts < 0:
                        raise ValueError("invalid delivery state")
                    allowed = {
                        "pending": {("in_flight", 1), ("failed", 1), ("delivered", 1),
                                    ("legacy_unknown", 0)},
                        "failed": {("in_flight", 1), ("failed", 1), ("delivered", 1)},
                        "in_flight": {("failed", 0), ("delivered", 0), ("delivery_unknown", 0)},
                        "delivery_unknown": {("delivered", 0)},
                        "legacy_unknown": {("delivered", 0)},
                        "delivered": set(),
                    }
                    if (status, attempts - current.attempts) not in allowed[current.status]:
                        raise ValueError("invalid delivery transition")
                    updated = record.get("updated_ts")
                    events[eid] = replace(current, status=status, attempts=attempts,
                                          updated_ts=None if updated is None else _timestamp(updated),
                                          last_error=None if record.get("last_error") is None
                                          else _safe_error(record["last_error"]))
                else:
                    raise ValueError("invalid record type")
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{number}: invalid journal record") from exc
    return events


class FeedbackOutbox:
    def __init__(self, path):
        self.path = os.path.realpath(os.path.abspath(os.fspath(path)))

    def events(self):
        with _journal_lock(self.path):
            return read_events(self.path)

    def retryable(self):
        return [e for e in self.events().values() if e.status in RETRYABLE_STATUSES]

    def append(self, channel, text, *, created_ts=None, event_id=None):
        created = _timestamp(time.time() if created_ts is None else created_ts)
        if not isinstance(channel, str) or not isinstance(text, str):
            raise ValueError("channel and text must be strings")
        eid = make_event_id(channel, created, text) if event_id is None else event_id
        if not isinstance(eid, str) or not eid:
            raise ValueError("event_id must be a nonempty string")
        with _journal_lock(self.path):
            existing = read_events(self.path).get(eid)
            if existing:
                if (existing.channel, existing.text, existing.created_ts) != (channel, text, created):
                    raise ValueError("conflicting event ID")
                return existing
            _append_line(self.path, dict(type="event", event_id=eid, channel=channel,
                                         text=text, created_ts=created))
            return FeedbackEvent(eid, channel, text, created)

    def _record(self, current, status, attempts, error=None):
        _append_line(self.path, dict(type="delivery", event_id=current.event_id, status=status,
                                    attempts=attempts, updated_ts=time.time(),
                                    last_error=None if error is None else _safe_error(error)))
        return read_events(self.path)[current.event_id]

    def mark_delivered(self, event_id):
        with _journal_lock(self.path):
            current = read_events(self.path)[event_id]
            if current.status == "delivered":
                return current
            increment = 1 if current.status in RETRYABLE_STATUSES else 0
            return self._record(current, "delivered", current.attempts + increment)

    def mark_failed(self, event_id, error):
        with _journal_lock(self.path):
            current = read_events(self.path)[event_id]
            if current.status not in RETRYABLE_STATUSES:
                return current
            return self._record(current, "failed", current.attempts + 1, error)

    def deliver(self, event_id, sender):
        """Send at most one automatic attempt unless prior failure is certified unsent."""
        with _journal_lock(self.path):
            current = read_events(self.path)[event_id]
            if current.status == "in_flight":
                return self._record(current, "delivery_unknown", current.attempts, "interrupted")
            if current.status not in RETRYABLE_STATUSES:
                return current
            current = self._record(current, "in_flight", current.attempts + 1)
            try:
                sender(current)
            except DeliveryNotSent as exc:
                return self._record(current, "failed", current.attempts, type(exc).__name__)
            except Exception as exc:
                return self._record(current, "delivery_unknown", current.attempts, type(exc).__name__)
            # If persistence fails, the durable in-flight record prevents resending.
            return self._record(current, "delivered", current.attempts)


def migrate_legacy_outbox(legacy_path, outbox_path):
    """Atomically import unknown-delivery events into a separate journal.

    Repeating the same migration returns the existing records. A different
    destination is refused. The source is never modified.
    """
    if os.path.realpath(legacy_path) == os.path.realpath(outbox_path):
        raise ValueError("source and destination must differ")
    imported = {}
    with open(legacy_path, encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                channel, text, ts = raw["channel"], raw["text"], _timestamp(raw["ts"])
                if not isinstance(channel, str) or not isinstance(text, str):
                    raise ValueError("invalid message")
                eid = make_event_id(channel, ts, text)
                event = FeedbackEvent(eid, channel, text, ts, status="legacy_unknown")
                if eid in imported and imported[eid] != event:
                    raise ValueError("conflicting event ID")
                imported[eid] = event
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{legacy_path}:{number}: invalid legacy event") from exc
    if not imported:
        return []
    with _journal_lock(os.fspath(outbox_path)):
        if os.path.exists(outbox_path):
            existing = read_events(outbox_path)
            if list(existing) != list(imported) or any(
                (existing[k].channel, existing[k].text, existing[k].created_ts, existing[k].status)
                != (v.channel, v.text, v.created_ts, v.status) for k, v in imported.items()
            ):
                raise FileExistsError("destination differs from the requested migration")
            return list(existing.values())
        directory = os.path.dirname(os.path.abspath(outbox_path))
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
                for event in imported.values():
                    fh.write(_line(dict(type="event", event_id=event.event_id, channel=event.channel,
                                        text=event.text, created_ts=event.created_ts)))
                    fh.write(_line(dict(type="delivery", event_id=event.event_id, status="legacy_unknown",
                                        attempts=0, updated_ts=None, last_error=None)))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, outbox_path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return list(imported.values())


def recover_journal(source_path, recovered_path):
    """Copy a valid journal prefix to a new file after a torn final append.

    The source is never changed. Corruption in a complete record is refused.
    The caller must reconcile any in-flight attempts before using the copy.
    """
    source = os.path.realpath(os.path.abspath(source_path))
    destination = os.path.realpath(os.path.abspath(recovered_path))
    if os.path.normcase(source) == os.path.normcase(destination):
        raise ValueError("recovery destination must differ from source")
    with _journal_lock(source):
        with open(source, "rb") as fh:
            data = fh.read()
    lines = data.splitlines(keepends=True)
    if not lines:
        raise ValueError("empty journal")
    if not lines[-1].endswith(b"\n"):
        try:
            json.loads(lines[-1].decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            lines.pop()
        else:
            lines[-1] += b"\n"
    with _journal_lock(destination):
        if os.path.exists(destination):
            raise FileExistsError(destination)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(destination), suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(b"".join(lines))
                fh.flush()
                os.fsync(fh.fileno())
            events = read_events(tmp)
            os.replace(tmp, destination)
            return events
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
