"""ccxt reports futures order minimums in contracts; paper orders are in base units."""
import pytest

from config.settings import BotConfig
from core.exchange import PaperExchange

SOL = "SOL/USDT:USDT"


def _exchange(metadata):
    exchange = PaperExchange.__new__(PaperExchange)
    exchange.config = BotConfig()
    exchange._balance = 100.0
    exchange._balance_source = None
    exchange.latency_ms = 0
    exchange.base_slippage_pct = 0.0
    exchange.partial_fill_chance = 0.0
    exchange.reject_chance = 0.0
    exchange.order_id = 0
    exchange.trade_history = []
    exchange.orders = {}
    exchange.positions = {}
    exchange._market_metadata = metadata
    exchange._market_metadata_error = None
    return exchange


def _sol_futures(contract_size):
    market = {"limits": {"amount": {"min": 1.0}, "cost": {"min": None}}}
    if contract_size is not None:
        market["contractSize"] = contract_size
    return {SOL: market}


def test_minimum_is_scaled_by_contract_size():
    market = _sol_futures(0.1)[SOL]
    assert PaperExchange._min_amount_in_base_units(market, market["limits"]) == pytest.approx(0.1)


@pytest.mark.parametrize("contract_size", [None, 0, -1, "junk", float("nan")])
def test_missing_or_unusable_contract_size_leaves_minimum_unscaled(contract_size):
    market = _sol_futures(contract_size)[SOL]
    assert PaperExchange._min_amount_in_base_units(market, market["limits"]) == 1.0


def test_no_amount_limit_means_no_minimum():
    assert PaperExchange._min_amount_in_base_units({}, {}) is None


def test_one_contract_of_sol_futures_is_accepted():
    # 0.1414 SOL is about $10, which is 1.4 contracts of 0.1 SOL.
    exchange = _exchange(_sol_futures(0.1))
    order = PaperExchange.create_market_order(exchange, SOL, "buy", 0.1414, {"price": 70.0})
    assert order["status"] == "closed", order.get("reject_reason")


def test_below_one_contract_is_still_rejected():
    exchange = _exchange(_sol_futures(0.1))
    order = PaperExchange.create_market_order(exchange, SOL, "buy", 0.05, {"price": 70.0})
    assert order["status"] == "rejected"
    assert "below market minimum 0.1" in order["reject_reason"]


def test_without_contract_size_the_old_behaviour_is_unchanged():
    exchange = _exchange(_sol_futures(None))
    order = PaperExchange.create_market_order(exchange, SOL, "buy", 0.1414, {"price": 70.0})
    assert order["status"] == "rejected"
    assert "below market minimum 1" in order["reject_reason"]
