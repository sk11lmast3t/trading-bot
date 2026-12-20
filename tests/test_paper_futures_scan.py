"""PaperExchange.fetch_active_symbols: linear USDT futures scan filtered by minimum order."""
from config.settings import BotConfig
from core.exchange import PaperExchange


class FakeVenue:
    id = "kucoinfutures"

    def __init__(self, tickers):
        self._tickers = tickers

    def fetch_tickers(self):
        return self._tickers


def swap(contract_size, min_contracts, *, linear=True, active=True, min_cost=None):
    limits = {"amount": {"min": min_contracts}}
    if min_cost is not None:
        limits["cost"] = {"min": min_cost}
    return {"swap": True, "linear": linear, "active": active,
            "contractSize": contract_size, "limits": limits}


def tick(volume, last):
    return {"quoteVolume": volume, "last": last}


def make_exchange(tickers, metadata, balance=8.0, cap_pct=0.40):
    exchange = PaperExchange.__new__(PaperExchange)
    exchange.config = BotConfig()
    exchange.config.risk.max_position_size_pct = cap_pct
    venue = FakeVenue(tickers)
    exchange._current_public = venue
    exchange._public_exchanges = [venue]
    exchange._market_metadata = metadata
    exchange._balance = balance
    exchange._balance_source = None
    return exchange


def futures_book():
    # minimum order notional = min_contracts * contractSize * price
    tickers = {
        "AAA/USDT:USDT": tick(30e6, 1.0),    # 0.5 * 1 * 1.0   = 0.50   -> ok
        "BBB/USDT:USDT": tick(20e6, 38.0),   # 0.1 * 1 * 38    = 3.80   -> above 3.20
        "CCC/USDT:USDT": tick(10e6, 3.0),    # 1.0 * 1 * 3.0   = 3.00   -> ok
        "DDD/USDT:USDT": tick(40e6, 1.0),    # linear False             -> out
        "EEE/USDT:USDT": tick(40e6, 1.0),    # inactive                 -> out
        "FFF/USDC:USDC": tick(40e6, 1.0),    # USDC-margined            -> out
        "USDC/USDT:USDT": tick(90e6, 1.0),   # stablecoin base          -> out
        "PEPE/USDT:USDT": tick(80e6, 1.0),   # excluded by name below   -> out
        "GGG/USDT:USDT": tick(1e6, 1.0),     # below the volume floor   -> out
        "HHH/USDT:USDT": tick(50e6, 1.0),    # cost.min 5 > cap         -> out
        "BTC/USDT": tick(99e6, 50000.0),     # spot-style symbol        -> never returned
    }
    metadata = {
        "AAA/USDT:USDT": swap(1.0, 0.5),
        "BBB/USDT:USDT": swap(1.0, 0.1),
        "CCC/USDT:USDT": swap(1.0, 1.0),
        "DDD/USDT:USDT": swap(1.0, 0.1, linear=False),
        "EEE/USDT:USDT": swap(1.0, 0.1, active=False),
        "FFF/USDC:USDC": swap(1.0, 0.1),
        "USDC/USDT:USDT": swap(1.0, 0.1),
        "PEPE/USDT:USDT": swap(1.0, 0.1),
        "GGG/USDT:USDT": swap(1.0, 0.1),
        "HHH/USDT:USDT": swap(1.0, 0.1, min_cost=5.0),
    }
    return tickers, metadata


EXCLUDE = ["USDT/USDT", "PEPE/USDT"]


def test_futures_scan_keeps_only_orderable_liquid_linear_usdt_swaps():
    tickers, metadata = futures_book()
    exchange = make_exchange(tickers, metadata)  # cap = 8 * 0.40 = 3.20
    result = exchange.fetch_active_symbols(limit=10, min_volume=3e6, exclude=EXCLUDE)
    assert result == ["AAA/USDT:USDT", "CCC/USDT:USDT"]


def test_futures_scan_respects_limit_and_volume_order():
    tickers, metadata = futures_book()
    exchange = make_exchange(tickers, metadata)
    assert exchange.fetch_active_symbols(limit=1, min_volume=3e6, exclude=EXCLUDE) == ["AAA/USDT:USDT"]


def test_futures_scan_cap_follows_balance_and_config():
    tickers, metadata = futures_book()
    small = make_exchange(tickers, metadata, balance=8.0, cap_pct=0.10)  # cap 0.80
    assert small.fetch_active_symbols(limit=10, min_volume=3e6, exclude=EXCLUDE) == ["AAA/USDT:USDT"]
    large = make_exchange(tickers, metadata, balance=100.0, cap_pct=0.40)  # cap 40
    # HHH (cost.min 5.0, 50M volume) now fits under the 40.0 cap and ranks first
    assert large.fetch_active_symbols(limit=10, min_volume=3e6, exclude=EXCLUDE) == [
        "HHH/USDT:USDT", "AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT"]


def test_futures_scan_scales_minimum_by_contract_size():
    # 1 contract = 100 base units at price 0.05 -> 5.0 notional, above the 3.20 cap
    tickers = {"ZZZ/USDT:USDT": tick(10e6, 0.05)}
    metadata = {"ZZZ/USDT:USDT": swap(100.0, 1.0)}
    exchange = make_exchange(tickers, metadata)
    assert exchange.fetch_active_symbols(limit=10, min_volume=3e6, exclude=EXCLUDE) == []


def test_futures_scan_has_no_spot_fallback():
    tickers = {"BBB/USDT:USDT": tick(20e6, 38.0), "BTC/USDT": tick(99e6, 50000.0)}
    metadata = {"BBB/USDT:USDT": swap(1.0, 0.1)}
    exchange = make_exchange(tickers, metadata)
    assert exchange.fetch_active_symbols(limit=10, min_volume=3e6, exclude=EXCLUDE) == []


def test_futures_scan_without_market_metadata_returns_nothing():
    tickers, _ = futures_book()
    exchange = make_exchange(tickers, {})
    assert exchange.fetch_active_symbols(limit=10, min_volume=3e6, exclude=EXCLUDE) == []


def test_spot_scan_is_unchanged():
    tickers = {"AAA/USDT": tick(30e6, 1.0), "BBB/USDT": tick(20e6, 2.0),
               "USDC/USDT": tick(99e6, 1.0), "LOW/USDT": tick(1e6, 1.0)}
    exchange = make_exchange(tickers, {})
    assert exchange.fetch_active_symbols(limit=10, min_volume=3e6) == ["AAA/USDT", "BBB/USDT"]


def test_spot_scan_still_falls_back_to_default_list_when_nothing_matches():
    exchange = make_exchange({"LOW/USDT": tick(1e6, 1.0)}, {})
    assert exchange.fetch_active_symbols(limit=10, min_volume=3e6) == [
        "BTC/USDT", "ETH/USDT", "SOL/USDT"]
