"""Optional, read-only CoinLobster whale-radar provider.

Only the documented radar endpoint is used. The public endpoint is keyless and
IP-rate-limited; the authenticated endpoint spends the documented 30 credits
per request. Radar rows are provider-generated analytics, not raw trades. No
historical replay integration is provided by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import uuid
from typing import Any

import requests

from core.feedback_outbox import _journal_lock
from core.whale_flow import WhaleFlowProvider, WhaleSignal, _normalize_ts

AVAILABLE = "available"
DISABLED = "disabled"
MISSING_CREDENTIALS = "missing_credentials"
UNAUTHORIZED = "unauthorized"
FORBIDDEN = "forbidden"
CREDIT_EXHAUSTED = "credit_exhausted"
RATE_LIMITED = "rate_limited"
TIMEOUT = "timeout"
NETWORK_ERROR = "network_error"
MALFORMED_RESPONSE = "malformed_response"
STALE_DATA = "stale_data"
INSUFFICIENT_COVERAGE = "insufficient_coverage"
UNAVAILABLE = "unavailable"

API_BASE = "https://coinlobster.com/api/ai/v1"
PUBLIC_BASE = "https://coinlobster.com/api/public"
RADAR_CREDIT_COST = 30
MAX_RESPONSE_BYTES = 256 * 1024
REQUIRED_ROOT_FIELDS = {
    "success", "window", "generatedAt", "isPro", "count", "lockedCount",
    "lockedUnusualCount", "freeCoins", "rows",
}
REQUIRED_ROW_FIELDS = {
    "blurred", "coin", "coldStart", "count", "direction", "lowCoverage", "unusual",
}


def _bool_env(name: str, default=False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _safe_symbol(value: str) -> str:
    """Normalize CCXT-like symbols to the provider's base coin field."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("symbol must be a nonempty string")
    return value.strip().split(":", 1)[0].split("/", 1)[0].upper()


def _generated_at_ms(value: Any) -> datetime:
    """Accept the observed 13-digit millisecond field, rejecting ambiguity.

    CoinLobster's public response supplies an integer ``generatedAt`` but its
    public documentation does not specify units. The observed response used
    epoch milliseconds. Other shapes fail closed rather than being guessed.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("generatedAt must be an integer")
    if not 1_000_000_000_000 <= value < 10_000_000_000_000:
        raise ValueError("generatedAt unit is not the observed millisecond form")
    try:
        return datetime.fromtimestamp(value / 1000.0, tz=timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError("generatedAt is outside the supported timestamp range") from exc


@dataclass(frozen=True)
class CoinLobsterSnapshot:
    """One validated provider-radar result with source and timing metadata."""

    status: str
    provider: str
    category: str
    requested_symbol: str
    original_coin: str | None
    normalized_symbol: str
    generated_at: datetime | None
    retrieved_at: datetime
    direction: str | None
    count: int | None
    source_delay_seconds: int
    low_coverage: bool | None
    unusual: bool | None
    blurred: bool | None
    reason: str

    @property
    def value(self) -> float | None:
        if self.status != AVAILABLE:
            return None
        if self.unusual is False:
            return 0.0
        if self.direction == "buy":
            return 1.0
        if self.direction == "sell":
            return -1.0
        return 0.0


class CoinLobsterProvider(WhaleFlowProvider):
    """Fetch and validate CoinLobster radar only when explicitly enabled.

    Calls are serialized and cached per provider instance. Paid attempts reserve
    the documented endpoint cost before sending, so a timeout cannot cause the
    local ceiling to be exceeded after an uncertain server-side outcome. The
    local ledger is conservative accounting, not a provider-reported balance.
    """

    name = "coinlobster_radar_analytics"

    def __init__(self, *, enabled=False, api_key=None, source="api", window="4h",
                 credit_ceiling=250, billing_cycle_id=None, budget_path=None,
                 poll_interval_seconds=3600, max_age_seconds=7200,
                 connect_timeout=3.05, read_timeout=8.0, max_attempts=2,
                 max_backoff_seconds=1.0, session=None, clock=None, sleeper=None):
        if source not in {"api", "public"}:
            raise ValueError("source must be 'api' or 'public'")
        if window not in {"1h", "4h", "24h"}:
            raise ValueError("window must be 1h, 4h, or 24h")
        numeric = (credit_ceiling, poll_interval_seconds, max_age_seconds,
                   connect_timeout, read_timeout, max_backoff_seconds)
        if not all(math.isfinite(float(x)) for x in numeric):
            raise ValueError("provider limits must be finite")
        if (type(credit_ceiling) is not int or not 0 <= credit_ceiling <= 250
                or poll_interval_seconds <= 0 or max_age_seconds <= 0
                or connect_timeout <= 0 or read_timeout <= 0
                or type(max_attempts) is not int or not 1 <= max_attempts <= 2
                or max_backoff_seconds < 0):
            raise ValueError("invalid provider limits")
        if source == "api" and enabled and not api_key:
            # Construction remains safe; signal_detail reports missing credentials.
            api_key = None
        self.enabled = bool(enabled)
        self.api_key = api_key
        self.source_mode = source
        self.window = window
        self.credit_ceiling = credit_ceiling
        self.billing_cycle_id = str(billing_cycle_id or "manual-no-reset")
        if not self.billing_cycle_id or len(self.billing_cycle_id) > 80:
            raise ValueError("billing_cycle_id must be a short nonempty value")
        self.budget_path = os.path.abspath(os.fspath(budget_path or self._default_budget_path()))
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.max_age_seconds = float(max_age_seconds)
        self.timeout = (float(connect_timeout), float(read_timeout))
        self.max_attempts = max_attempts
        self.max_backoff_seconds = float(max_backoff_seconds)
        self.session = session or requests.Session()
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.sleeper = sleeper or time.sleep
        self._lock = threading.RLock()
        self._cached_payload = None
        self._cached_at = 0.0
        self._cached_error: tuple[str, str] | None = None
        self._server_exhausted = False

    @staticmethod
    def _default_budget_path():
        root = (os.getenv("LOCALAPPDATA") or os.getenv("XDG_STATE_HOME")
                or str(Path.home() / ".local" / "state"))
        return os.path.join(root, "rea-coinlobster", "credit-ledger.json")

    @classmethod
    def from_environment(cls, *, session=None, enabled=None):
        source = os.getenv("COINLOBSTER_SOURCE", "api").strip().lower()
        return cls(
            enabled=_bool_env("COINLOBSTER_ENABLED", False) if enabled is None else bool(enabled),
            api_key=os.getenv("COINLOBSTER_API_KEY") or None,
            source=source,
            window=os.getenv("COINLOBSTER_WINDOW", "4h").strip().lower(),
            credit_ceiling=int(os.getenv("COINLOBSTER_CREDIT_CEILING", "250")),
            billing_cycle_id=os.getenv("COINLOBSTER_BILLING_CYCLE_ID") or None,
            budget_path=os.getenv("COINLOBSTER_BUDGET_PATH") or None,
            poll_interval_seconds=float(os.getenv("COINLOBSTER_POLL_INTERVAL_SECONDS", "3600")),
            max_age_seconds=float(os.getenv("COINLOBSTER_MAX_AGE_SECONDS", "7200")),
            session=session,
        )

    def _record_reservation(self, endpoint: str, symbol="*") -> tuple[bool, str, str | None]:
        """Durably reserve credits before paid calls; cycle IDs are operator-set."""
        path = self.budget_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with _journal_lock(path):
            try:
                with open(path, encoding="utf-8") as stream:
                    ledger = json.load(stream)
            except FileNotFoundError:
                ledger = {"cycles": {}, "blocked_cycles": [], "events": []}
            except (OSError, ValueError, TypeError):
                return False, "credit_ledger_unreadable", None
            if not isinstance(ledger, dict):
                return False, "credit_ledger_invalid", None
            cycles = ledger.setdefault("cycles", {})
            blocked = ledger.setdefault("blocked_cycles", [])
            events = ledger.setdefault("events", [])
            if (not isinstance(cycles, dict) or not isinstance(blocked, list)
                    or not isinstance(events, list)):
                return False, "credit_ledger_invalid", None
            used = cycles.get(self.billing_cycle_id, 0)
            if type(used) is not int or used < 0:
                return False, "credit_ledger_invalid", None
            cost = RADAR_CREDIT_COST if self.source_mode == "api" else 0
            if self.source_mode == "api":
                if self.billing_cycle_id in blocked or self._server_exhausted:
                    return False, "provider_reported_credit_exhaustion", None
                if used + cost > self.credit_ceiling:
                    return False, "local_credit_ceiling_reached", None
                cycles[self.billing_cycle_id] = used + cost
            request_id = uuid.uuid4().hex
            events.append({"request_id": request_id,
                           "request_time": self.clock().astimezone(timezone.utc).isoformat(),
                           "endpoint": endpoint, "symbol": symbol,
                           "status": "in_flight", "credits_reserved": cost})
            ledger["events"] = events[-1000:]
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=os.path.dirname(path),
                                                 prefix="coinlobster_budget_", suffix=".tmp",
                                                 delete=False) as stream:
                    json.dump(ledger, stream, sort_keys=True, allow_nan=False)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    temporary = stream.name
                os.replace(temporary, path)
            except OSError:
                if temporary:
                    try:
                        os.unlink(temporary)
                    except OSError:
                        pass
                return False, "credit_ledger_write_failed", None
        return True, "", request_id

    def _finish_reservation(self, request_id, status):
        """Append outcome metadata without persisting request headers or bodies."""
        if not request_id:
            return
        path = self.budget_path
        with _journal_lock(path):
            try:
                with open(path, encoding="utf-8") as stream:
                    ledger = json.load(stream)
            except (OSError, ValueError, TypeError):
                return
            events = ledger.get("events")
            if not isinstance(events, list):
                return
            events.append({"request_id": request_id, "completed_at":
                           self.clock().astimezone(timezone.utc).isoformat(), "status": status})
            ledger["events"] = events[-1000:]
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=os.path.dirname(path),
                                                 prefix="coinlobster_budget_", suffix=".tmp",
                                                 delete=False) as stream:
                    json.dump(ledger, stream, sort_keys=True, allow_nan=False)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    temporary = stream.name
                os.replace(temporary, path)
            except OSError:
                if temporary:
                    try:
                        os.unlink(temporary)
                    except OSError:
                        pass

    def _mark_server_exhausted(self):
        if self.source_mode != "api":
            return
        path = self.budget_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with _journal_lock(path):
            try:
                with open(path, encoding="utf-8") as stream:
                    ledger = json.load(stream)
            except (OSError, ValueError, TypeError):
                ledger = {"cycles": {}, "blocked_cycles": [], "events": []}
            ledger.setdefault("blocked_cycles", [])
            if self.billing_cycle_id not in ledger["blocked_cycles"]:
                ledger["blocked_cycles"].append(self.billing_cycle_id)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=os.path.dirname(path),
                                                 prefix="coinlobster_budget_", suffix=".tmp",
                                                 delete=False) as stream:
                    json.dump(ledger, stream, sort_keys=True, allow_nan=False)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    temporary = stream.name
                os.replace(temporary, path)
            finally:
                if temporary and os.path.exists(temporary):
                    os.unlink(temporary)
        self._server_exhausted = True

    def _status_result(self, symbol, status, reason, generated_at=None,
                       original_coin=None, direction=None, count=None,
                       low_coverage=None, unusual=None, blurred=None,
                       source_delay_seconds=0, retrieved_at=None):
        return CoinLobsterSnapshot(
            status=status, provider=self.name, category="provider_analytics",
            requested_symbol=str(symbol), original_coin=original_coin,
            normalized_symbol=_safe_symbol(symbol), generated_at=generated_at,
            retrieved_at=retrieved_at or self.clock().astimezone(timezone.utc),
            direction=direction, count=count, source_delay_seconds=source_delay_seconds,
            low_coverage=low_coverage,
            unusual=unusual, blurred=blurred, reason=reason)

    def _read_bounded_body(self, response) -> bytes:
        content_length = response.headers.get("Content-Length") if response.headers else None
        if content_length is not None:
            try:
                if int(content_length) > MAX_RESPONSE_BYTES:
                    raise ValueError("response_too_large")
            except (TypeError, ValueError) as exc:
                if str(exc) == "response_too_large":
                    raise
                raise ValueError("invalid_content_length") from exc
        chunks, size = [], 0
        iterator = getattr(response, "iter_content", None)
        if callable(iterator):
            for chunk in iterator(chunk_size=8192):
                if not chunk:
                    continue
                size += len(chunk)
                if size > MAX_RESPONSE_BYTES:
                    raise ValueError("response_too_large")
                chunks.append(chunk)
        else:
            body = response.content
            size = len(body)
            if size > MAX_RESPONSE_BYTES:
                raise ValueError("response_too_large")
            chunks.append(body)
        return b"".join(chunks)

    def _request_payload(self) -> tuple[str, dict | None, str]:
        if self.source_mode == "api" and not self.api_key:
            return MISSING_CREDENTIALS, None, "COINLOBSTER_API_KEY_not_set"
        endpoint = (f"{API_BASE}/whales/radar" if self.source_mode == "api"
                    else f"{PUBLIC_BASE}/whale-radar")
        endpoint_name = "/whales/radar" if self.source_mode == "api" else "/whale-radar"
        headers = {"Accept": "application/json"}
        if self.source_mode == "api":
            headers["Authorization"] = f"Bearer {self.api_key}"
        last_status, last_reason = NETWORK_ERROR, "request_failed"
        for attempt in range(self.max_attempts):
            allowed, reason, request_id = self._record_reservation(endpoint_name)
            if not allowed:
                return CREDIT_EXHAUSTED, None, reason
            response = None
            try:
                response = self.session.get(endpoint, params={"window": self.window},
                                            headers=headers, timeout=self.timeout, stream=True,
                                            allow_redirects=False)
                code = int(response.status_code)
                if code == 401:
                    self._finish_reservation(request_id, "unauthorized")
                    return UNAUTHORIZED, None, "http_401"
                if code == 403:
                    self._finish_reservation(request_id, "forbidden")
                    return FORBIDDEN, None, "http_403"
                if code == 402:
                    self._finish_reservation(request_id, "credit_exhausted")
                    self._mark_server_exhausted()
                    return CREDIT_EXHAUSTED, None, "http_402"
                if code == 429:
                    self._finish_reservation(request_id, "rate_limited")
                    last_status, last_reason = RATE_LIMITED, "http_429"
                elif code >= 500:
                    self._finish_reservation(request_id, f"http_{code}")
                    last_status, last_reason = NETWORK_ERROR, f"http_{code}"
                elif code < 200 or code >= 300:
                    self._finish_reservation(request_id, f"http_{code}")
                    return NETWORK_ERROR, None, f"http_{code}"
                else:
                    content_type = str((response.headers or {}).get("Content-Type", "")).lower()
                    if "application/json" not in content_type:
                        self._finish_reservation(request_id, "malformed_response")
                        return MALFORMED_RESPONSE, None, "unexpected_content_type"
                    body = self._read_bounded_body(response)
                    try:
                        payload = json.loads(body.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        self._finish_reservation(request_id, "malformed_response")
                        return MALFORMED_RESPONSE, None, "invalid_json"
                    self._finish_reservation(request_id, "http_200")
                    return AVAILABLE, payload, ""
            except requests.Timeout:
                self._finish_reservation(request_id, "timeout_credit_use_unknown")
                last_status, last_reason = TIMEOUT, "request_timeout"
            except requests.RequestException as exc:
                message = str(exc)
                if self.api_key:
                    message = message.replace(self.api_key, "<redacted>")
                # Never return exception text: it can contain request details.
                self._finish_reservation(request_id, "network_error_credit_use_unknown")
                last_status, last_reason = NETWORK_ERROR, type(exc).__name__
            except (OSError, ValueError) as exc:
                self._finish_reservation(request_id, "malformed_response")
                if str(exc) in {"response_too_large", "invalid_content_length"}:
                    return MALFORMED_RESPONSE, None, str(exc)
                last_status, last_reason = NETWORK_ERROR, type(exc).__name__
            finally:
                if response is not None:
                    close = getattr(response, "close", None)
                    if callable(close):
                        close()
            if attempt + 1 < self.max_attempts:
                delay = min(self.max_backoff_seconds * (2 ** attempt), self.max_backoff_seconds)
                self.sleeper(delay)
        return last_status, None, last_reason

    def _get_payload(self):
        with self._lock:
            now = time.monotonic()
            if self._cached_payload is not None and now - self._cached_at < self.poll_interval_seconds:
                return AVAILABLE, self._cached_payload, ""
            if self._cached_error is not None and now - self._cached_at < min(60.0, self.poll_interval_seconds):
                return self._cached_error[0], None, self._cached_error[1]
            status, payload, reason = self._request_payload()
            self._cached_at = time.monotonic()
            if status == AVAILABLE:
                self._cached_payload = payload
                self._cached_error = None
            else:
                self._cached_payload = None
                self._cached_error = (status, reason)
            return status, payload, reason

    def snapshot(self, symbol: str, asof=None) -> CoinLobsterSnapshot:
        requested = _normalize_ts(asof if asof is not None else self.clock())
        decision_at = requested.to_pydatetime().replace(tzinfo=timezone.utc)
        retrieved = self.clock().astimezone(timezone.utc)
        normalized = _safe_symbol(symbol)
        if not self.enabled:
            return self._status_result(symbol, DISABLED, "feature_flag_disabled", retrieved_at=retrieved)
        if self.source_mode == "api" and not self.api_key:
            return self._status_result(symbol, MISSING_CREDENTIALS, "missing_api_key", retrieved_at=retrieved)
        try:
            status, payload, reason = self._get_payload()
        except Exception as exc:
            # Local ledger/lock/transport failures are never allowed to become
            # an uncaught strategy exception or expose exception text.
            return self._status_result(symbol, NETWORK_ERROR, type(exc).__name__,
                                       retrieved_at=retrieved)
        if status != AVAILABLE:
            return self._status_result(symbol, status, reason, retrieved_at=retrieved)
        if not isinstance(payload, dict) or not REQUIRED_ROOT_FIELDS.issubset(payload):
            return self._status_result(symbol, MALFORMED_RESPONSE, "missing_root_fields", retrieved_at=retrieved)
        if payload.get("success") is not True or payload.get("window") != self.window:
            return self._status_result(symbol, MALFORMED_RESPONSE, "invalid_success_or_window", retrieved_at=retrieved)
        if type(payload.get("isPro")) is not bool:
            return self._status_result(symbol, MALFORMED_RESPONSE, "invalid_plan_flag", retrieved_at=retrieved)
        if (any(type(payload.get(key)) is not int or payload[key] < 0
                for key in ("count", "lockedCount", "lockedUnusualCount"))
                or not isinstance(payload.get("freeCoins"), list)
                or any(not isinstance(coin, str) for coin in payload["freeCoins"])):
            return self._status_result(symbol, MALFORMED_RESPONSE, "invalid_root_metadata",
                                       retrieved_at=retrieved)
        source_delay = 0 if payload["isPro"] else 3600
        rows = payload.get("rows")
        if not isinstance(rows, list):
            return self._status_result(symbol, MALFORMED_RESPONSE, "rows_not_array", retrieved_at=retrieved)
        try:
            generated = _generated_at_ms(payload["generatedAt"])
        except ValueError:
            return self._status_result(symbol, MALFORMED_RESPONSE, "invalid_generated_at", retrieved_at=retrieved)
        if generated > retrieved + pd_timedelta_seconds(300):
            return self._status_result(symbol, MALFORMED_RESPONSE, "generated_at_in_future",
                                       generated_at=generated, retrieved_at=retrieved)
        age = (retrieved - generated).total_seconds() + source_delay
        if generated > decision_at + pd_timedelta_seconds(5):
            return self._status_result(symbol, STALE_DATA, "provider_data_after_decision_time",
                                       generated_at=generated, source_delay_seconds=source_delay,
                                       retrieved_at=retrieved)
        if age > self.max_age_seconds:
            return self._status_result(symbol, STALE_DATA, "radar_snapshot_stale",
                                       generated_at=generated, source_delay_seconds=source_delay,
                                       retrieved_at=retrieved)
        matches = []
        for row in rows:
            if not isinstance(row, dict) or not REQUIRED_ROW_FIELDS.issubset(row):
                return self._status_result(symbol, MALFORMED_RESPONSE, "invalid_radar_row",
                                           generated_at=generated, retrieved_at=retrieved)
            if not isinstance(row["coin"], str) or not row["coin"]:
                return self._status_result(symbol, MALFORMED_RESPONSE, "invalid_coin",
                                           generated_at=generated, retrieved_at=retrieved)
            if type(row["count"]) is not int or row["count"] < 0:
                return self._status_result(symbol, MALFORMED_RESPONSE, "invalid_count",
                                           generated_at=generated, retrieved_at=retrieved)
            if not all(type(row[key]) is bool for key in ("blurred", "coldStart", "lowCoverage", "unusual")):
                return self._status_result(symbol, MALFORMED_RESPONSE, "invalid_quality_flags",
                                           generated_at=generated, retrieved_at=retrieved)
            try:
                row_coin = _safe_symbol(row["coin"])
            except ValueError:
                return self._status_result(symbol, MALFORMED_RESPONSE, "invalid_coin",
                                           generated_at=generated, retrieved_at=retrieved)
            if row_coin == normalized:
                matches.append(row)
        if len(matches) > 1:
            return self._status_result(symbol, MALFORMED_RESPONSE, "duplicate_coin_rows",
                                       generated_at=generated, retrieved_at=retrieved)
        if not matches:
            return self._status_result(symbol, INSUFFICIENT_COVERAGE, "coin_not_in_radar_response",
                                       generated_at=generated, retrieved_at=retrieved)
        row = matches[0]
        if not isinstance(row["direction"], str):
            return self._status_result(symbol, MALFORMED_RESPONSE, "invalid_direction_type",
                                       generated_at=generated, retrieved_at=retrieved)
        direction = row["direction"]
        if row["lowCoverage"] or row["coldStart"]:
            status, why = INSUFFICIENT_COVERAGE, "radar_row_has_limited_coverage"
        elif direction not in {"buy", "sell"}:
            status, why = UNAVAILABLE, "direction_unknown"
        elif not row["unusual"]:
            status, why = AVAILABLE, "no_unusual_provider_signal"
        else:
            status, why = AVAILABLE, "provider_analytics_direction"
        return self._status_result(
            symbol, status, why, generated_at=generated,
            original_coin=row["coin"], direction=direction, count=row["count"],
            low_coverage=row["lowCoverage"], unusual=row["unusual"], blurred=row["blurred"],
            source_delay_seconds=source_delay,
            retrieved_at=retrieved)

    def signal_detail(self, symbol: str, ts) -> WhaleSignal:
        snap = self.snapshot(symbol, asof=ts)
        return WhaleSignal(str(symbol), _normalize_ts(ts), snap.value, snap.status,
                           self.name, snap.reason)


def pd_timedelta_seconds(value: float):
    """Small helper avoiding a pandas import in the network adapter."""
    from datetime import timedelta
    return timedelta(seconds=float(value))


def provider_from_environment(*, enabled=None):
    """Construct an optional provider; never performs I/O during construction."""
    return CoinLobsterProvider.from_environment(enabled=enabled)
