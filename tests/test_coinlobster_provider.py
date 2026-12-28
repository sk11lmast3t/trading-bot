"""Offline CoinLobster radar validation and safety tests."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import time

import pytest
import requests

from core.coinlobster_provider import (
    API_BASE, AVAILABLE, CREDIT_EXHAUSTED, DISABLED, FORBIDDEN,
    INSUFFICIENT_COVERAGE, MALFORMED_RESPONSE, MISSING_CREDENTIALS,
    NETWORK_ERROR, RATE_LIMITED, STALE_DATA, UNAUTHORIZED, UNAVAILABLE,
    CoinLobsterProvider,
)


class Response:
    def __init__(self, status=200, body=None, content_type="application/json"):
        self.status_code = status
        self._body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.headers = {"Content-Type": content_type, "Content-Length": str(len(self._body))}
        self.closed = False

    def iter_content(self, chunk_size):
        yield self._body

    def close(self):
        self.closed = True


class Session:
    def __init__(self, response=None, error=None, delay=0.0):
        self.response = response or Response(body=payload())
        self.error = error
        self.delay = delay
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if self.delay:
            time.sleep(self.delay)
        if self.error:
            raise self.error
        return self.response


def payload(*, now=None, rows=None, **overrides):
    now = now or datetime.now(timezone.utc)
    body = {
        "success": True,
        "window": "4h",
        "generatedAt": int(now.timestamp() * 1000),
        "isPro": False,
        "count": 1,
        "lockedCount": 0,
        "lockedUnusualCount": 0,
        "freeCoins": ["BTC"],
        "rows": [row() if rows is None else r for r in rows] if rows is not None else [row()],
    }
    body.update(overrides)
    return body


def row(**overrides):
    value = {"coin": "BTC", "direction": "buy", "count": 7,
             "unusual": True, "lowCoverage": False,
             "coldStart": False, "blurred": False}
    value.update(overrides)
    return value


def provider(tmp_path, *, response=None, session=None, **kwargs):
    return CoinLobsterProvider(
        enabled=True, api_key="fixture-secret", source="api",
        budget_path=tmp_path / "credit-ledger.json", session=session or Session(response),
        max_backoff_seconds=0, sleeper=lambda _delay: None, **kwargs)


def test_disabled_feature_makes_no_http_request(tmp_path):
    session = Session()
    p = CoinLobsterProvider(enabled=False, api_key="fixture-secret", session=session,
                            budget_path=tmp_path / "budget.json")
    assert p.signal_detail("BTC/USDT", datetime.now(timezone.utc)).status == DISABLED
    assert session.calls == []


def test_missing_api_key_is_reported_without_http_request(tmp_path):
    session = Session()
    p = CoinLobsterProvider(enabled=True, source="api", api_key=None, session=session,
                            budget_path=tmp_path / "budget.json")
    assert p.signal_detail("BTC/USDT", datetime.now(timezone.utc)).status == MISSING_CREDENTIALS
    assert session.calls == []


def test_authenticated_request_uses_bearer_header_and_documented_query_only(tmp_path):
    session = Session()
    p = provider(tmp_path, session=session)
    result = p.snapshot("BTC/USDT:USDT")
    assert result.status == AVAILABLE
    url, kwargs = session.calls[0]
    assert url == f"{API_BASE}/whales/radar"
    assert kwargs["headers"]["Authorization"] == "Bearer fixture-secret"
    assert kwargs["params"] == {"window": "4h"}
    assert "fixture-secret" not in url
    assert kwargs["allow_redirects"] is False
    assert kwargs["timeout"] == (3.05, 8.0)


def test_public_mode_is_keyless_and_logs_zero_reserved_credits(tmp_path):
    session = Session()
    p = CoinLobsterProvider(enabled=True, source="public", session=session,
                            budget_path=tmp_path / "budget.json")
    result = p.snapshot("BTC/USDT")
    assert result.status == AVAILABLE
    url, kwargs = session.calls[0]
    assert url == "https://coinlobster.com/api/public/whale-radar"
    assert "Authorization" not in kwargs["headers"]
    ledger = json.loads((tmp_path / "budget.json").read_text())
    assert ledger["events"][0]["credits_reserved"] == 0


def test_success_preserves_provider_analytics_category_and_available_metadata(tmp_path):
    p = provider(tmp_path, response=Response(body=payload()))
    result = p.snapshot("BTC/USDT")
    assert result.status == AVAILABLE
    assert result.provider == "coinlobster_radar_analytics"
    assert result.category == "provider_analytics"
    assert result.original_coin == "BTC"
    assert result.normalized_symbol == "BTC"
    assert result.direction == "buy" and result.value == 1.0
    assert result.source_delay_seconds == 3600
    assert result.generated_at.tzinfo == timezone.utc
    assert result.retrieved_at.tzinfo == timezone.utc
    # Radar is an aggregate, not an executed trade with fabricated event fields.
    assert not hasattr(result, "trade_id")
    assert not hasattr(result, "exchange")
    assert not hasattr(result, "usd_notional")


@pytest.mark.parametrize("status,expected", [(401, UNAUTHORIZED), (403, FORBIDDEN),
                                                (402, CREDIT_EXHAUSTED)])
def test_auth_failures_are_not_retried(tmp_path, status, expected):
    session = Session(Response(status=status, body={"error": "not available"}))
    p = provider(tmp_path, session=session)
    assert p.snapshot("BTC/USDT").status == expected
    assert len(session.calls) == 1
    if status == 402:
        assert p.snapshot("BTC/USDT").status == CREDIT_EXHAUSTED
        assert len(session.calls) == 1


@pytest.mark.parametrize("status,expected", [(429, RATE_LIMITED), (503, NETWORK_ERROR)])
def test_transient_http_status_uses_bounded_retry(tmp_path, status, expected):
    class TransientTwice:
        def __init__(self):
            self.calls = []

        def get(self, url, **kwargs):
            self.calls.append((url, kwargs))
            return Response(status=status, body={"error": "temporary"})

    session = TransientTwice()
    p = provider(tmp_path, session=session, max_attempts=2)
    assert p.snapshot("BTC/USDT").status == expected
    assert len(session.calls) == 2


@pytest.mark.parametrize("error,expected", [
    (requests.ConnectTimeout("fixture-secret timed out"), "timeout"),
    (requests.ReadTimeout("fixture-secret timed out"), "timeout"),
    (requests.ConnectionError("fixture-secret disconnected"), NETWORK_ERROR),
])
def test_network_errors_are_bounded_and_secret_redacted(tmp_path, error, expected):
    session = Session(error=error)
    p = provider(tmp_path, session=session, max_attempts=2)
    result = p.snapshot("BTC/USDT")
    assert result.status == expected
    assert "fixture-secret" not in result.reason
    assert len(session.calls) == 2


def test_unexpected_content_type_empty_body_and_malformed_json_fail_closed(tmp_path):
    for response in (Response(body={"success": True}, content_type="text/html"),
                     Response(body=b"", content_type="application/json"),
                     Response(body=b"{broken", content_type="application/json")):
        result = provider(tmp_path, response=response).snapshot("BTC/USDT")
        assert result.status == MALFORMED_RESPONSE


@pytest.mark.parametrize("case", [
    "missing_root_fields", "missing_row_fields", "bad_count", "bad_direction",
])
def test_unexpected_or_malformed_schema_fails_closed(tmp_path, case):
    # Build timestamped payloads at test time so a long full-suite run cannot
    # turn these schema fixtures stale before this assertion is reached.
    if case == "missing_root_fields":
        body = {"success": True}
    elif case == "missing_row_fields":
        body = payload(rows=[{"coin": "BTC"}])
    elif case == "bad_count":
        body = payload(rows=[row(count=True)])
    else:
        body = payload(rows=[row(direction=3)])
    assert provider(tmp_path, response=Response(body=body)).snapshot("BTC/USDT").status == MALFORMED_RESPONSE


def test_response_size_is_bounded(tmp_path):
    response = Response(body=b" " * (256 * 1024 + 1))
    assert provider(tmp_path, response=response).snapshot("BTC/USDT").status == MALFORMED_RESPONSE


def test_stale_snapshot_and_missing_timestamp_are_not_signals(tmp_path):
    now = datetime.now(timezone.utc)
    stale = payload(now=now - timedelta(hours=3))
    assert provider(tmp_path, response=Response(body=stale), max_age_seconds=7200).snapshot(
        "BTC/USDT").status == STALE_DATA
    no_time = payload()
    del no_time["generatedAt"]
    assert provider(tmp_path, response=Response(body=no_time)).snapshot("BTC/USDT").status == MALFORMED_RESPONSE


def test_future_snapshot_is_not_used_for_a_past_decision(tmp_path):
    now = datetime.now(timezone.utc)
    decision = now - timedelta(minutes=5)
    result = provider(tmp_path, response=Response(body=payload(now=now))).snapshot(
        "BTC/USDT", asof=decision)
    assert result.status == STALE_DATA
    assert result.value is None


def test_unknown_direction_and_insufficient_coverage_do_not_become_directional(tmp_path):
    unknown = provider(tmp_path, response=Response(body=payload(rows=[row(direction="unknown")]))).snapshot("BTC")
    thin = provider(tmp_path, response=Response(body=payload(rows=[row(lowCoverage=True)]))).snapshot("BTC")
    absent = provider(tmp_path, response=Response(body=payload(rows=[]))).snapshot("BTC")
    assert unknown.status == UNAVAILABLE and unknown.value is None
    assert thin.status == INSUFFICIENT_COVERAGE and thin.value is None
    assert absent.status == INSUFFICIENT_COVERAGE and absent.value is None


def test_valid_non_unusual_row_is_available_but_has_no_directional_value(tmp_path):
    result = provider(tmp_path, response=Response(body=payload(rows=[row(unusual=False)]))).snapshot("BTC")
    assert result.status == AVAILABLE
    assert result.reason == "no_unusual_provider_signal"
    assert result.value == 0.0


def test_duplicate_coin_rows_are_rejected(tmp_path):
    result = provider(tmp_path, response=Response(body=payload(rows=[row(), row(direction="sell")]))).snapshot("BTC")
    assert result.status == MALFORMED_RESPONSE


def test_sell_direction_and_symbol_normalization(tmp_path):
    p = provider(tmp_path, response=Response(body=payload(rows=[row(coin="BTC", direction="sell")])))
    signal = p.signal_detail("btc/USDT:USDT", datetime.now(timezone.utc))
    assert signal.status == AVAILABLE
    assert signal.value == -1.0


def test_cache_reuses_identical_global_radar_request(tmp_path):
    session = Session()
    p = provider(tmp_path, session=session, poll_interval_seconds=60)
    at = datetime.now(timezone.utc)
    p.signal_detail("BTC/USDT", at)
    p.signal_detail("ETH/USDT", at)
    assert len(session.calls) == 1


def test_concurrent_symbols_share_one_radar_request(tmp_path):
    session = Session(delay=0.05)
    p = provider(tmp_path, session=session, poll_interval_seconds=60)
    at = datetime.now(timezone.utc)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda symbol: p.signal_detail(symbol, at),
                                ["BTC/USDT"] * 8))
    assert len(session.calls) == 1
    assert all(result.status == AVAILABLE for result in results)


def test_credit_ceiling_is_durable_and_never_implicitly_resets(tmp_path):
    session = Session()
    p = provider(tmp_path, session=session, credit_ceiling=30,
                 billing_cycle_id="billing-cycle-a", poll_interval_seconds=0.001)
    now = datetime.now(timezone.utc)
    assert p.snapshot("BTC", now).status == AVAILABLE
    p._cached_at = 0
    assert p.snapshot("BTC", now).status == CREDIT_EXHAUSTED
    assert len(session.calls) == 1
    ledger = json.loads((tmp_path / "credit-ledger.json").read_text())
    assert ledger["cycles"]["billing-cycle-a"] == 30
    assert ledger["events"][0]["credits_reserved"] == 30
    # A new cycle is only used after an explicit operator-supplied ID change.
    next_cycle = provider(tmp_path, session=Session(), credit_ceiling=30,
                          billing_cycle_id="billing-cycle-b")
    assert next_cycle.snapshot("BTC", now).status == AVAILABLE


def test_budget_ledger_never_records_key_or_response_body(tmp_path):
    p = provider(tmp_path, session=Session())
    p.snapshot("BTC/USDT")
    stored = (tmp_path / "credit-ledger.json").read_text()
    assert "fixture-secret" not in stored
    assert "direction" not in stored
    ledger = json.loads(stored)
    assert any(event.get("endpoint") == "/whales/radar" for event in ledger["events"])
    assert any(event.get("status") == "http_200" for event in ledger["events"])


def test_unwritable_credit_ledger_fails_safely_without_http(tmp_path):
    parent = tmp_path / "not-a-directory"
    parent.write_text("sentinel")
    session = Session()
    p = CoinLobsterProvider(enabled=True, api_key="fixture-secret", session=session,
                            budget_path=parent / "ledger.json")
    result = p.snapshot("BTC/USDT")
    assert result.status == NETWORK_ERROR
    assert session.calls == []


def test_provider_from_environment_reads_feature_flag_without_http(monkeypatch, tmp_path):
    from core.coinlobster_provider import provider_from_environment
    monkeypatch.setenv("COINLOBSTER_ENABLED", "true")
    monkeypatch.setenv("COINLOBSTER_SOURCE", "public")
    monkeypatch.setenv("COINLOBSTER_BUDGET_PATH", str(tmp_path / "ledger.json"))
    p = provider_from_environment()
    assert p.enabled is True and p.source_mode == "public"
    assert not (tmp_path / "ledger.json").exists()


def test_strategy_wires_provider_only_when_feature_flag_is_enabled(monkeypatch):
    import core.strategies as strategies
    import core.trend_sr_live as trend_live
    from config.settings import BotConfig

    received = []

    class StrategyStub:
        def __init__(self, config, flow_provider=None):
            received.append(flow_provider)

    monkeypatch.setattr(trend_live, "TrendSrProbStrategy", StrategyStub)
    monkeypatch.setenv("COINLOBSTER_ENABLED", "false")
    cfg = BotConfig()
    cfg.strategy.active_strategy = "trend_sr_prob"
    assert cfg.strategy.coinlobster_enabled is False
    strategies.get_strategy(cfg)
    assert received[-1] is None

    monkeypatch.setenv("COINLOBSTER_ENABLED", "true")
    monkeypatch.setenv("COINLOBSTER_SOURCE", "public")
    cfg.strategy.coinlobster_enabled = True
    strategies.get_strategy(cfg)
    assert received[-1].enabled is True
    assert received[-1].source_mode == "public"


def test_existing_trend_strategy_flow_fallback_remains_fail_closed():
    from core.strategies import Signal, TradeSetup
    from core.trend_sr_live import TrendSrProbStrategy

    class Unavailable:
        def signal_detail(self, symbol, ts):
            from core.whale_flow import WhaleSignal
            return WhaleSignal(symbol, ts, None, "unavailable", "fixture", "no_data")

    strategy = TrendSrProbStrategy.__new__(TrendSrProbStrategy)
    strategy.flow_provider = Unavailable()
    strategy.clock = lambda: datetime.now(timezone.utc)
    strategy.last_reason = ""
    strategy.last_flow = None
    strategy.analyze = lambda _df: TradeSetup(Signal.LONG, 100, 95, 110, .8, "trend_sr_prob")
    result = strategy.analyze_for_symbol(object(), "BTC/USDT")
    assert result.signal == Signal.HOLD
    assert strategy.last_reason == "flow_unavailable_or_conflicting"
