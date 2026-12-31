"""
Unified Exchange Connector & Paper Trading Simulator
Supports CCXT live futures/spot connectivity as well as offline paper trading.
Execution Quality Enhancements (P1):
- Order state machine (pending -> open/filled/partial/rejected/cancelled)
- Retry with exponential backoff on transient errors
- Slippage estimation from orderbook depth
- Post-only / reduce-only order flags
- Paper trading realism: latency, slippage, partial fills, rejects
"""
import ccxt
import pandas as pd
import logging
import math
import time
import random
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from datetime import datetime

logger = logging.getLogger(__name__)

# Exchanges whose public candle endpoint returns at most this many rows per request.
# KuCoin spot returns at most 1500 per request; paging by `since` verified live (6102 rows, 5 requests).
_CANDLE_REQUEST_CAPS = {'kucoinfutures': 200, 'kucoin': 1500}


class OrderState(Enum):
    PENDING = "pending"
    OPEN = "open"
    PARTIAL = "partial"
    FILLED = "filled"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    UNKNOWN = "unknown"


@dataclass
class OrderRecord:
    id: str
    symbol: str
    side: str
    type: str
    amount: float
    price: Optional[float]
    state: OrderState = OrderState.PENDING
    filled: float = 0.0
    remaining: float = 0.0
    fee: float = 0.0
    average_price: Optional[float] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    last_error: Optional[str] = None
    retry_count: int = 0

    def __post_init__(self):
        self.remaining = self.amount


class SlippageModel:
    """Estimates slippage from orderbook depth for a given notional size."""

    def __init__(self, depth_levels: int = 10):
        self.depth_levels = depth_levels

    def estimate(self, orderbook: Dict, side: str, amount: float, mid_price: float) -> float:
        """Return estimated slippage percentage (0.0 to 1.0)."""
        if not orderbook or amount <= 0 or mid_price <= 0:
            return 0.0

        book_side = orderbook.get('asks' if side in ('buy', 'long') else 'bids', [])
        if not book_side:
            return 0.01  # conservative fallback

        cumulative = 0.0
        weighted_price_sum = 0.0
        for level in book_side[:self.depth_levels]:
            price = float(level[0])
            qty = float(level[1])
            take = min(qty, amount - cumulative)
            weighted_price_sum += price * take
            cumulative += take
            if cumulative >= amount:
                break

        if cumulative == 0:
            return 0.01

        avg_fill_price = weighted_price_sum / cumulative
        if side in ('buy', 'long'):
            slippage = (avg_fill_price - mid_price) / mid_price
        else:
            slippage = (mid_price - avg_fill_price) / mid_price

        return max(0.0, slippage)


class RetryHandler:
    """Exponential backoff retry for transient exchange errors."""

    def __init__(self, max_retries: int = 3, base_ms: int = 500, max_ms: int = 5000):
        self.max_retries = max_retries
        self.base_ms = base_ms
        self.max_ms = max_ms

    def should_retry(self, error: Exception, attempt: int) -> bool:
        if attempt >= self.max_retries:
            return False
        msg = str(error).lower()
        transient = ('network' in msg or 'timeout' in msg or '502' in msg or
                     '503' in msg or '504' in msg or 'rate limit' in msg or
                     'temporarily' in msg or 'unavailable' in msg)
        return transient

    def backoff_ms(self, attempt: int) -> int:
        return min(self.base_ms * (2 ** attempt), self.max_ms)


class ExchangeConnector:
    def __init__(self, config):
        self.config = config
        self.exchange = None
        self.exec_cfg = config.execution
        self.retry = RetryHandler(
            max_retries=self.exec_cfg.max_order_retries,
            base_ms=self.exec_cfg.retry_backoff_base_ms,
            max_ms=self.exec_cfg.retry_backoff_max_ms,
        )
        self.slippage_model = SlippageModel(depth_levels=self.exec_cfg.slippage_depth_levels)
        self.orders: Dict[str, OrderRecord] = {}

    def connect(self):
        ec = self.config.exchange
        exchange_class = getattr(ccxt, ec.name, ccxt.binance)
        params = {
            'apiKey': ec.api_key,
            'secret': ec.api_secret,
            'enableRateLimit': True,
            'options': {'defaultType': 'future'},
        }
        if ec.api_passphrase:
            params['password'] = ec.api_passphrase
        if ec.testnet:
            params['sandbox'] = True
        self.exchange = exchange_class(params)
        logger.info(f"Connected to {ec.name} (sandbox={ec.testnet})")
        return self

    def fetch_ohlcv(self, symbol: str, timeframe: str = '1m', limit: int = 200) -> pd.DataFrame:
        ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df = df.set_index('timestamp')
        return df

    def fetch_orderbook(self, symbol: str, limit: int = 20) -> Dict:
        """Fetch a public order book using a venue-supported depth.

        KuCoin Futures only accepts 20 or 100 levels. Validate before calling so
        an unsupported value cannot raise on every cycle; callers treat None as
        "order book unavailable".
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit not in (20, 100):
            logger.warning(
                "Skipping public order-book use for %s: unsupported limit %r (use 20 or 100)",
                symbol, limit,
            )
            return None
        return self.exchange.fetch_order_book(symbol, limit)

    def fetch_balance(self) -> Dict:
        return self.exchange.fetch_balance()

    def get_position(self, symbol: str) -> Optional[Dict]:
        try:
            positions = self.exchange.fetch_positions([symbol])
            self.position_check_error = None
            for pos in positions:
                if pos['symbol'] == symbol and float(pos.get('contracts', 0)) > 0:
                    return pos
        except Exception as e:
            self.position_check_error = str(e)
            logger.error(f"Error fetching position for {symbol}: {e}")
        return None

    def set_leverage(self, symbol: str, leverage: int):
        try:
            self.exchange.set_leverage(leverage, symbol)
        except Exception as e:
            logger.warning(f"Leverage error on {symbol}: {e}")

    def fetch_active_symbols(self, limit: int = 50, min_volume: float = 5_000_000.0,
                             exclude: Optional[List[str]] = None) -> List[str]:
        """Fetch all active USDT pairs ranked by 24h trading volume."""
        exclude_set = set(exclude or [
            'USDC/USDT', 'TUSD/USDT', 'BUSD/USDT', 'FDUSD/USDT', 'USDP/USDT',
            'EUR/USDT', 'USD1/USDT', 'DAI/USDT', 'USTC/USDT', 'RLUSD/USDT'
        ])
        try:
            tickers = self.exchange.fetch_tickers()
            valid = []
            for sym, t in tickers.items():
                if not sym.endswith('/USDT') or sym in exclude_set:
                    continue
                vol = t.get('quoteVolume', 0) or 0
                if vol >= min_volume:
                    valid.append((sym, vol))
            valid.sort(key=lambda x: x[1], reverse=True)
            symbols = [s[0] for s in valid[:limit]]
            return symbols if symbols else ['BTC/USDT', 'ETH/USDT', 'SOL/USDT']
        except Exception as e:
            logger.warning(f"Error fetching active symbols: {e}. Falling back to default list.")
            return ['BTC/USDT', 'ETH/USDT', 'SOL/USDT']

    def _build_params(self, params: dict, post_only: bool = False,
                      reduce_only: bool = False) -> dict:
        p = dict(params or {})
        if post_only:
            p['postOnly'] = True
        if reduce_only:
            p['reduceOnly'] = True
        return p

    def create_order_with_retry(self, symbol: str, order_type: str, side: str,
                                amount: float, price: Optional[float] = None,
                                params: dict = None,
                                post_only: bool = False,
                                reduce_only: bool = False,
                                check_slippage: bool = True) -> Optional[OrderRecord]:
        """Create an order with retry, slippage check, and state tracking."""
        order_id = f"ord_{int(time.time()*1000)}_{random.randint(1000,9999)}"
        order = OrderRecord(
            id=order_id, symbol=symbol, side=side, type=order_type,
            amount=amount, price=price,
        )
        self.orders[order_id] = order

        # Slippage check for market orders
        if check_slippage and self.exec_cfg.slippage_model_enabled and order_type == 'market':
            try:
                requested_depth = getattr(
                    getattr(self.config, "strategy", None), "orderbook_depth", 20)
                depth = requested_depth if requested_depth in (20, 100) else 20
                orderbook = self.fetch_orderbook(symbol, limit=depth)
                ticker = self.exchange.fetch_ticker(symbol)
                mid_price = (ticker.get('bid', 0) + ticker.get('ask', 0)) / 2 or ticker.get('last', 0)
                if mid_price > 0:
                    est_slippage = self.slippage_model.estimate(orderbook, side, amount, mid_price)
                    if est_slippage > self.exec_cfg.max_slippage_pct:
                        order.state = OrderState.REJECTED
                        order.last_error = f"Estimated slippage {est_slippage*100:.2f}% exceeds max {self.exec_cfg.max_slippage_pct*100:.2f}%"
                        logger.warning(f"[{symbol}] Order rejected: {order.last_error}")
                        return order
            except Exception as e:
                logger.warning(f"[{symbol}] Slippage check failed: {e}")

        # Retry loop
        attempt = 0
        while True:
            try:
                order.state = OrderState.OPEN
                p = self._build_params(params, post_only=post_only, reduce_only=reduce_only)
                result = self.exchange.create_order(symbol, order_type, side, amount, price, p)
                if not isinstance(result, dict):
                    order.state = OrderState.UNKNOWN
                    order.last_error = "Order submission returned no usable acknowledgement; execution is unknown"
                    logger.error("[%s] %s", symbol, order.last_error)
                    return order
                if result.get('id'):
                    order.id = str(result['id'])
                # Query the exchange once: create_order responses are often
                # acknowledgements with missing or null fill fields.
                try:
                    fetched = self.exchange.fetch_order(order.id, symbol)
                except Exception as fetch_error:
                    order.state = OrderState.UNKNOWN
                    order.last_error = f"Order accepted but fill status is unknown: {fetch_error}"
                    logger.error("[%s] %s", symbol, order.last_error)
                    return order
                data = fetched or result or {}
                raw_filled = data.get('filled')
                raw_remaining = data.get('remaining')
                raw_average = data.get('average')
                order.filled = float(raw_filled) if raw_filled is not None else 0.0
                order.remaining = float(raw_remaining) if raw_remaining is not None else max(0.0, amount - order.filled)
                order.average_price = (float(raw_average) if raw_average is not None
                                       else (float(price) if price is not None else None))
                fee = data.get('fee') or {}
                raw_fee = fee.get('cost') if isinstance(fee, dict) else None
                order.fee = float(raw_fee) if raw_fee is not None else 0.0
                status = str(data.get('status') or '').lower()
                if order.filled > 0 and order.remaining <= 0 or status in ('closed', 'filled'):
                    order.state = OrderState.FILLED
                    if order.filled <= 0:
                        order.filled = amount
                elif order.filled > 0:
                    order.state = OrderState.PARTIAL
                elif status in ('rejected', 'canceled', 'cancelled', 'expired'):
                    order.state = {'rejected': OrderState.REJECTED, 'canceled': OrderState.CANCELLED,
                                   'cancelled': OrderState.CANCELLED, 'expired': OrderState.EXPIRED}[status]
                else:
                    order.state = OrderState.UNKNOWN
                    order.last_error = f"Order {order.id} has no confirmed fill (status={status or 'missing'})"
                    logger.error("[%s] %s", symbol, order.last_error)
                    return order
                logger.info(
                    f"[{symbol}] Order filled: {side} {order.filled}/{amount} @ "
                    f"{order.average_price} (fee: {order.fee})"
                )
                return order
            except Exception as e:
                order.last_error = str(e)
                flat_markers = ("position is zero", "position is flat", "no position", "position not found",
                                "position does not exist", "position size is zero")
                if reduce_only and any(marker in str(e).lower() for marker in flat_markers):
                    order.state = OrderState.REJECTED
                    logger.warning("[%s] Close rejected because position is already flat: %s", symbol, e)
                    return order
                ambiguous_markers = ("network", "timeout", "timed out", "connection", "unavailable", "gateway")
                if any(marker in str(e).lower() for marker in ambiguous_markers):
                    order.state = OrderState.UNKNOWN
                    order.last_error = f"Order submission may have reached exchange; status unknown: {e}"
                    logger.error("[%s] %s", symbol, order.last_error)
                    return order
                if self.retry.should_retry(e, attempt):
                    attempt += 1
                    order.retry_count = attempt
                    delay_ms = self.retry.backoff_ms(attempt - 1)
                    logger.warning(
                        f"[{symbol}] Order attempt {attempt} failed: {e}. "
                        f"Retrying in {delay_ms}ms..."
                    )
                    time.sleep(delay_ms / 1000.0)
                    continue
                order.state = OrderState.REJECTED
                logger.error(f"[{symbol}] Order rejected after {attempt+1} attempts: {e}")
                return order

    def create_market_order(self, symbol: str, side: str, amount: float, params: dict = None,
                           reduce_only: bool = False):
        return self.create_order_with_retry(
            symbol, 'market', side, amount, None, params,
            reduce_only=reduce_only, check_slippage=True,
        )

    def create_limit_order(self, symbol: str, side: str, amount: float, price: float,
                           params: dict = None, post_only: bool = False):
        return self.create_order_with_retry(
            symbol, 'limit', side, amount, price, params,
            post_only=self.exec_cfg.post_only or post_only,
            check_slippage=False,
        )

    def create_best_bid_ask_limit_order(self, symbol: str, side: str, amount: float,
                                        post_only: bool = True, params: dict = None):
        """Place a post-only limit order at the best bid (buy) or best ask (sell)."""
        try:
            orderbook = self.fetch_orderbook(symbol, limit=20)
        except Exception as e:
            logger.warning(f'[{symbol}] Failed to fetch orderbook for best-bid/ask: {e}')
            return None
        if not orderbook:
            return None
        if side in ('buy', 'long'):
            book = orderbook.get('bids') or []
        else:
            book = orderbook.get('asks') or []
        if not book:
            return None
        best_price = float(book[0][0])
        return self.create_limit_order(symbol, side, amount, best_price,
                                       params=params, post_only=post_only)

    def check_maker_fill(self, symbol: str, order_id: str, limit_price: float, side: str):
        """Poll a live maker limit order; return updated OrderRecord (or None)."""
        order = self.orders.get(order_id)
        if order is None:
            return None
        try:
            raw = self.exchange.fetch_order(order_id, symbol)
        except Exception as e:
            logger.warning(f'[{symbol}] fetch_order {order_id} failed: {e}')
            return order
        filled = float(raw.get('filled', 0.0))
        status = raw.get('status', '').lower()
        if filled > 0:
            order.filled = filled
            order.remaining = order.amount - filled
            order.average_price = float(raw.get('average', limit_price))
            order.state = OrderState.FILLED if filled >= order.amount else OrderState.PARTIAL
        elif status in ('closed', 'filled'):
            order.state = OrderState.FILLED
            order.filled = order.amount
        elif status in ('canceled', 'cancelled'):
            order.state = OrderState.CANCELLED
        elif status in ('rejected',):
            order.state = OrderState.REJECTED
        return order

    def create_stop_loss(self, symbol: str, side: str, amount: float, stop_price: float):
        params = {'stopPrice': stop_price}
        if self.exec_cfg.reduce_only_stops:
            params['reduceOnly'] = True
        return self.create_order_with_retry(
            symbol, 'stop_market', side, amount, None, params,
            reduce_only=self.exec_cfg.reduce_only_stops,
            check_slippage=True,
        )

    def cancel_all_orders(self, symbol: str):
        self.exchange.cancel_all_orders(symbol)

    def get_order(self, order_id: str) -> Optional[OrderRecord]:
        return self.orders.get(order_id)

    def get_orders(self, symbol: Optional[str] = None) -> List[OrderRecord]:
        if symbol:
            return [o for o in self.orders.values() if o.symbol == symbol]
        return list(self.orders.values())


class PaperExchange:
    def __init__(self, config):
        self.config = config
        self.exec_cfg = config.execution
        self._balance = config.scalping.initial_capital
        self._balance_source = None
        self.positions = {}
        self.trade_history = []
        self.order_id = 0
        self.orders = {}
        self.latency_ms = self.exec_cfg.paper_latency_ms
        self.base_slippage_pct = self.exec_cfg.paper_slippage_pct
        self.partial_fill_chance = self.exec_cfg.paper_partial_fill_chance
        self.reject_chance = self.exec_cfg.paper_reject_chance
        self._public_exchanges = []
        self._current_public = None
        self._requested_leverage = {}
        self._orderbook_last_warning = {}
        self._orderbook_cache = {}
        self._init_public_exchanges()

    @property
    def balance(self):
        if self._balance_source is not None:
            return float(self._balance_source.current_balance)
        return self._balance

    @balance.setter
    def balance(self, value):
        if self._balance_source is not None:
            self._balance_source.current_balance = float(value)
        else:
            self._balance = float(value)

    def bind_balance_source(self, source):
        """Use the risk manager as the balance authority for bot-managed paper trades."""
        self._balance_source = source

    def fetch_orderbook(self, symbol, limit=20):
        """Read public depth for a paper execution reference."""
        ex = self._current_public
        if ex is None or not callable(getattr(ex, "fetch_order_book", None)):
            return None
        try:
            return ex.fetch_order_book(symbol, limit=limit)
        except Exception as exc:
            logger.warning("Public paper quote unavailable for %s: %s", symbol, exc)
            return None

    def _init_public_exchanges(self):
        name = str(self.config.exchange.name).lower()
        ex_class = getattr(ccxt, name, None)
        if ex_class is None:
            raise ValueError(f"Unknown candle exchange: {name}")
        try:
            self._current_public = ex_class({'enableRateLimit': True})
        except Exception as e:
            logger.error("failed to initialize candle exchange %s: %s", name, e)
            raise
        self._public_exchanges = [self._current_public]
        self._market_metadata = {}
        self._market_metadata_error = None
        load_markets = getattr(self._current_public, 'load_markets', None)
        if callable(load_markets):
            try:
                markets = load_markets()
                if isinstance(markets, dict) and markets:
                    self._market_metadata = markets
                else:
                    self._market_metadata_error = "exchange returned no market metadata"
                    logger.warning("public market limits are unavailable for %s", name)
            except Exception as e:
                self._market_metadata_error = str(e)
                logger.warning("could not load public market limits for %s: %s",
                               name, e)
        logger.info("Pinned candle source to %s", getattr(self._current_public, 'id', name))

    @staticmethod
    def _fetch_ohlcv_paged(ex, symbol, timeframe, limit, since, cap):
        """Fetch ``limit`` newest candles from an exchange that caps one request.

        KuCoin Futures returns at most ``cap`` candles starting at the window
        start, so a single large request returns the OLDEST candles and the
        newest ones look stale. Walk forward in ``cap``-sized pages instead.
        """
        step = int(ex.parse_timeframe(timeframe) * 1000)
        now_ms = int(ex.milliseconds())
        start = int(since) if since is not None else now_ms - int(limit) * step
        rows, seen = [], set()
        for _ in range(int(math.ceil(limit / cap)) + 2):
            page = ex.fetch_ohlcv(symbol, timeframe, since=start, limit=cap)
            if not page:
                break
            for row in page:
                if row[0] not in seen:
                    seen.add(row[0])
                    rows.append(row)
            newest = page[-1][0]
            if newest + step >= now_ms:
                break
            start = newest + step
        rows.sort(key=lambda row: row[0])
        return rows[-int(limit):]

    def fetch_ohlcv(self, symbol: str, timeframe: str = '1m', limit: int = 200, since=None):
        ex = self._current_public
        if ex is None:
            logger.error("no pinned candle exchange for %s %s; skipping", symbol, timeframe)
            return None
        try:
            cap = _CANDLE_REQUEST_CAPS.get(getattr(ex, 'id', ''))
            if cap and limit > cap:
                from core.candle_cache import CACHE_MIN_LIMIT, fetch_candles_cached
                if since is None and limit >= CACHE_MIN_LIMIT:
                    # Very long histories: fetch once, then only the newest candles.
                    cache = self.__dict__.setdefault("_big_candle_cache", {})
                    ohlcv = fetch_candles_cached(cache, ex, symbol, timeframe, limit, cap,
                                                 self._fetch_ohlcv_paged)
                else:
                    ohlcv = self._fetch_ohlcv_paged(ex, symbol, timeframe, limit, since, cap)
            elif since is None:
                ohlcv = ex.fetch_ohlcv(symbol, timeframe, limit=limit)
            else:
                ohlcv = ex.fetch_ohlcv(symbol, timeframe, since=int(since), limit=limit)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df = df.set_index('timestamp')
            return df
        except Exception as e:
            logger.error("pinned candle exchange %s failed for %s %s: %s; skipping bar",
                         getattr(ex, 'id', self.config.exchange.name), symbol, timeframe, e)
            return None

    def fetch_orderbook(self, symbol: str, limit: int = 20):
        """Fetch public market context only; this method cannot submit an order."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit not in (20, 100):
            self._warn_orderbook_once(symbol, f"unsupported configured limit {limit!r}; use 20 or 100")
            return None
        cache_key = (str(symbol), limit)
        cached = getattr(self, "_orderbook_cache", {}).get(cache_key)
        if cached and time.monotonic() - cached[0] <= 5.0:
            return cached[1]
        ex = self._current_public
        if ex is None or not callable(getattr(ex, 'fetch_order_book', None)):
            self._warn_orderbook_once(symbol, "public order-book endpoint unavailable")
            getattr(self, "_orderbook_cache", {})[cache_key] = (time.monotonic(), None)
            return None
        try:
            book = ex.fetch_order_book(symbol, limit=limit)
            self._orderbook_cache[cache_key] = (time.monotonic(), book)
            return book
        except Exception as e:
            self._warn_orderbook_once(symbol, f"public order-book request failed: {e}")
            self._orderbook_cache[cache_key] = (time.monotonic(), None)
            return None

    def _warn_orderbook_once(self, symbol, message):
        warnings = getattr(self, "_orderbook_last_warning", None)
        if warnings is None:
            warnings = self._orderbook_last_warning = {}
        key = (str(symbol), str(message))
        now = time.monotonic()
        if now - warnings.get(key, 0.0) >= 300.0:
            logger.warning("Skipping public order-book use for %s: %s", symbol, message)
            warnings[key] = now


    def _simulate_latency(self):
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000.0)

    def _simulate_slippage(self, price: float, side: str) -> float:
        slippage = random.uniform(0, self.base_slippage_pct)
        if side in ('buy', 'long'):
            return price * (1 + slippage)
        return price * (1 - slippage)

    def _simulate_outcome(self) -> Optional[str]:
        """Returns None if order proceeds, or a reject reason."""
        if random.random() < self.reject_chance:
            return "Simulated order rejection"
        return None

    def fetch_balance(self) -> Dict:
        self._simulate_latency()
        return {'USDT': {'free': self.balance, 'total': self.balance}}

    def get_position(self, symbol: str) -> Optional[Dict]:
        self._simulate_latency()
        return self.positions.get(symbol)

    def set_leverage(self, symbol: str, leverage: int):
        adaptive = getattr(self.config, 'adaptive_leverage', None)
        trend_sr = getattr(self.config, 'trend_sr_sizing', None)
        maximum = min(float(adaptive.max_leverage), 3.0) if adaptive and adaptive.enabled else 1.0
        if trend_sr is not None and trend_sr.enabled and not (adaptive and adaptive.enabled):
            maximum = float(trend_sr.lev_max)       # opt-in trend_sr_prob sizing only
        value = float(leverage)
        if not math.isfinite(value) or value < 1.0 or value > maximum:
            raise ValueError("Paper leverage is outside the configured safe range")
        self._requested_leverage[symbol] = value

    def update_mark_price(self, symbol: str, price: float):
        position = self.positions.get(symbol)
        try:
            value = float(price)
        except (TypeError, ValueError):
            return
        if position and math.isfinite(value) and value > 0:
            position['markPrice'] = value
            position['mark_price'] = value

    def liquidation_price(self, symbol: str):
        position = self.positions.get(symbol)
        if not position:
            return None
        if getattr(getattr(self.config, 'trend_sr_sizing', None), 'enabled', False):
            from core.trend_sr_sizing import (
                SizingParams, estimated_liquidation_price, liquidation_cost_rates,
                liquidation_distance,
            )
            try:
                side = {'long': 1, 'short': -1}[position['side']]
                leverage = float(position['leverage'])
                params = SizingParams.from_config(self.config)
                costs = liquidation_cost_rates(self.config, entry_fill=True)
                distance = liquidation_distance(leverage, params, side=side,
                    margin_mode=position.get('marginMode', 'isolated'), **costs)
                # A fully collateralized long can have no positive liquidation price.
                if side == 1 and distance >= 1:
                    if float(position['entryPrice']) <= 0 or float(position['contracts']) <= 0:
                        raise ValueError("Invalid position")
                    return None
                return estimated_liquidation_price(
                    float(position['entryPrice']), float(position['contracts']), side, leverage,
                    params, margin_mode=position.get('marginMode', 'isolated'), **costs)
            except (KeyError, AttributeError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Invalid paper liquidation inputs") from exc
        from core.replay_accounting import liquidation_distance
        from core.trend_sr_sizing import liquidation_cost_rates
        try:
            direction = {'long': 1, 'short': -1}[position['side']]
            entry = float(position['entryPrice'])
            leverage = float(position['leverage'])
            distance = liquidation_distance(leverage,
                float(self.config.adaptive_leverage.maintenance_margin_rate),
                side=direction, **liquidation_cost_rates(self.config, entry_fill=True))
            if not math.isfinite(entry) or entry <= 0:
                raise ValueError('invalid entry')
            boundary = entry * (1 - direction * distance)
            return None if direction == 1 and boundary <= 0 else boundary
        except (KeyError, AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Invalid paper liquidation inputs') from exc

    @staticmethod
    def _min_amount_in_base_units(market, limits):
        """Smallest order size in base-currency units, or None if there is no limit.

        ccxt reports ``limits.amount.min`` in contracts for futures markets, while
        paper orders are sized in base units. One contract is ``contractSize`` base
        units (KuCoin Futures SOL: 0.1), so the limit is scaled by it. Markets with
        no usable contractSize (spot) are left unscaled.
        """
        min_amount = (limits.get('amount') or {}).get('min')
        if min_amount is None:
            return None
        contract_size = market.get('contractSize') if isinstance(market, dict) else None
        try:
            contract_size = float(contract_size)
        except (TypeError, ValueError):
            contract_size = 1.0
        if not math.isfinite(contract_size) or contract_size <= 0:
            contract_size = 1.0
        return float(min_amount) * contract_size

    def create_market_order(self, symbol: str, side: str, amount: float, params: dict = None) -> Dict:
        self._simulate_latency()
        params = params if isinstance(params, dict) else {}
        price = params.get('price')
        reason = None
        if getattr(self, '_market_metadata_error', None):
            reason = "Public market limits are unavailable; paper order rejected safely"
        try:
            amount, price = float(amount), float(price)
        except (TypeError, ValueError):
            reason = "Execution amount and price must be finite positive numbers"
        if reason is None and (not math.isfinite(amount) or amount <= 0 or
                               not math.isfinite(price) or price <= 0):
            reason = "Execution amount and price must be finite positive numbers"
        if reason is None and str(side).lower() not in ('buy', 'sell', 'long', 'short'):
            reason = f"Unsupported paper order side: {side}"
        adaptive = getattr(self.config, 'adaptive_leverage', None)
        adaptive_enabled = bool(adaptive and adaptive.enabled)
        trend_sr = getattr(self.config, 'trend_sr_sizing', None)
        trend_enabled = bool(trend_sr is not None and trend_sr.enabled and not adaptive_enabled)
        try:
            leverage = float(params.get(
                'leverage', getattr(self, '_requested_leverage', {}).get(symbol, 1.0)))
        except (TypeError, ValueError):
            leverage = float('nan')
        if reason is None:
            max_pct = float(getattr(self.config.risk, 'max_position_size_pct', 1.0))
            max_pct_allowed = (min(float(adaptive.max_gross_exposure_pct), 1.50)
                               if adaptive_enabled else
                               min(float(trend_sr.max_gross_exposure_pct), 8.0)
                               if trend_enabled else 1.0)
            if not math.isfinite(max_pct) or not 0 < max_pct <= max_pct_allowed:
                reason = "Paper position notional cap is outside the configured exposure limit"
            elif not adaptive_enabled and float(self.config.scalping.leverage) != 1.0:
                reason = "Adaptive leverage is disabled; paper mode requires exactly 1x leverage"
            elif not math.isfinite(leverage) or leverage < 1.0:
                reason = "Paper leverage must be finite and at least 1x"
            elif trend_enabled and not float(trend_sr.lev_min) <= leverage <= float(trend_sr.lev_max):
                reason = "Paper leverage is outside the trend_sr_sizing range"
            elif not adaptive_enabled and not trend_enabled and leverage != 1.0:
                reason = "Adaptive leverage is disabled; paper orders require 1x"
            elif adaptive_enabled and leverage != 1.0 and not (
                    float(adaptive.min_leverage) <= leverage <= min(float(adaptive.max_leverage), 3.0)):
                reason = "Paper leverage is outside the configured adaptive range"
            max_notional = self.balance * max_pct
            if adaptive_enabled or trend_enabled:
                gross_pct = (min(float(adaptive.max_gross_exposure_pct), 1.50) if adaptive_enabled
                             else float(trend_sr.max_gross_exposure_pct))
                margin_pct = (min(float(adaptive.max_margin_allocation_pct), 0.50) if adaptive_enabled
                              else min(float(trend_sr.max_margin_allocation_pct), 0.50))
                current_gross = current_margin = unrealized = 0.0
                for position in self.positions.values():
                    entry = float(position.get('entryPrice') or 0.0)
                    mark = float(position.get('markPrice') or entry)
                    contracts = float(position.get('contracts') or 0.0)
                    current_gross += mark * contracts
                    current_margin += float(position.get('margin') or
                                             (mark * contracts / max(float(position.get('leverage') or 1.0), 1.0)))
                    unrealized += ((mark - entry) * contracts *
                                   (1.0 if position.get('side') == 'long' else -1.0))
                equity = self.balance + unrealized
                max_notional = min(max_notional, max(0.0, equity * gross_pct - current_gross))
                required_margin = amount * price / leverage
                margin_cap = equity * margin_pct
                available_margin = max(0.0, min(equity - current_margin,
                                                margin_cap - current_margin))
                if required_margin > available_margin + 1e-9:
                    reason = (f"Required margin {required_margin:.8f} exceeds "
                              f"available margin {available_margin:.8f}")
            else:
                required_margin = amount * price
                available_margin = self.balance
                if required_margin > available_margin + 1e-9:
                    reason = (f"Required margin {required_margin:.8f} exceeds "
                              f"available balance {available_margin:.8f}")
        if reason is None:
            if amount * price > max_notional + 1e-9:
                reason = (f"Paper order notional {amount * price:.8f} exceeds "
                          f"configured maximum {max_notional:.8f}")
        if reason is None:
            metadata = getattr(self, '_market_metadata', {})
            if metadata and symbol not in metadata:
                reason = f"Paper order rejected: no market metadata for {symbol}"
            market = metadata.get(symbol, {}) if isinstance(metadata, dict) else {}
            limits = market.get('limits', {}) if isinstance(market, dict) else {}
            min_cost = ((limits.get('cost') or {}).get('min'))
            min_amount = self._min_amount_in_base_units(market, limits)
            if reason is None and min_cost is not None and amount * price < float(min_cost):
                reason = (f"Paper order notional {amount * price:.8f} is below "
                          f"market minimum {float(min_cost):.8f}")
            elif reason is None and min_amount is not None and amount < min_amount:
                reason = (f"Paper order amount {amount:.12g} is below "
                          f"market minimum {min_amount:.12g}")
        if reason is not None:
            self.order_id += 1
            order = {
                'id': f"paper_{self.order_id}", 'symbol': symbol, 'side': side,
                'amount': amount if isinstance(amount, (int, float)) else 0.0,
                'price': 0.0, 'status': 'rejected',
                'timestamp': datetime.now().isoformat(), 'reject_reason': reason,
            }
            self.trade_history.append(order)
            return order
        reject_reason = self._simulate_outcome()
        if reject_reason:
            self.order_id += 1
            order = {
                'id': f"paper_{self.order_id}",
                'symbol': symbol,
                'side': side,
                'amount': amount,
                'price': 0.0,
                'status': 'rejected',
                'timestamp': datetime.now().isoformat(),
                'reject_reason': reject_reason,
            }
            self.trade_history.append(order)
            return order

        # Partial fill simulation
        fill_ratio = 1.0
        if random.random() < self.partial_fill_chance:
            fill_ratio = random.uniform(0.5, 0.95)

        filled_amount = amount * fill_ratio
        price = self._simulate_slippage(price, side)
        if not math.isfinite(price) or price <= 0:
            self.order_id += 1
            order = {
                'id': f"paper_{self.order_id}", 'symbol': symbol, 'side': side,
                'amount': amount, 'filled': 0.0, 'price': 0.0, 'status': 'rejected',
                'timestamp': datetime.now().isoformat(),
                'reject_reason': "Simulated execution price is not finite and positive",
            }
            self.trade_history.append(order)
            return order
        if filled_amount * price > max_notional + 1e-9:
            self.order_id += 1
            order = {
                'id': f"paper_{self.order_id}", 'symbol': symbol, 'side': side,
                'amount': amount, 'filled': 0.0, 'price': 0.0, 'status': 'rejected',
                'timestamp': datetime.now().isoformat(),
                'reject_reason': (f"Slippage-adjusted paper notional {filled_amount * price:.8f} "
                                  f"exceeds configured maximum {max_notional:.8f}"),
            }
            self.trade_history.append(order)
            return order
        filled_margin = filled_amount * price / leverage
        if filled_margin > available_margin + 1e-9:
            self.order_id += 1
            order = {
                'id': f"paper_{self.order_id}", 'symbol': symbol, 'side': side,
                'amount': amount, 'filled': 0.0, 'price': 0.0, 'status': 'rejected',
                'timestamp': datetime.now().isoformat(),
                'reject_reason': "Slippage-adjusted fill exceeds available paper margin",
            }
            self.trade_history.append(order)
            return order
        metadata = getattr(self, '_market_metadata', {})
        market = metadata.get(symbol, {}) if isinstance(metadata, dict) else {}
        limits = market.get('limits', {}) if isinstance(market, dict) else {}
        min_cost = (limits.get('cost') or {}).get('min')
        min_amount = self._min_amount_in_base_units(market, limits)
        if ((min_cost is not None and filled_amount * price < float(min_cost)) or
                (min_amount is not None and filled_amount < min_amount)):
            self.order_id += 1
            order = {
                'id': f"paper_{self.order_id}", 'symbol': symbol, 'side': side,
                'amount': amount, 'filled': 0.0, 'price': 0.0, 'status': 'rejected',
                'timestamp': datetime.now().isoformat(),
                'reject_reason': "Simulated fill is below the exchange market minimum",
            }
            self.trade_history.append(order)
            return order

        self.order_id += 1
        order = {
            'id': f"paper_{self.order_id}",
            'symbol': symbol,
            'side': side,
            'amount': amount,
            'filled': filled_amount,
            'price': price,
            'status': 'partial' if fill_ratio < 1.0 else 'closed',
            'timestamp': datetime.now().isoformat(),
        }
        self.orders[order['id']] = order

        if side in ['buy', 'long']:
            self.positions[symbol] = {
                'symbol': symbol,
                'side': 'long',
                'contracts': filled_amount,
                'entryPrice': price,
                'markPrice': price,
                'leverage': leverage,
                'margin': filled_margin,
                'timestamp': datetime.now().isoformat(),
            }
        else:
            self.positions[symbol] = {
                'symbol': symbol,
                'side': 'short',
                'contracts': filled_amount,
                'entryPrice': price,
                'markPrice': price,
                'leverage': leverage,
                'margin': filled_margin,
                'timestamp': datetime.now().isoformat(),
            }
        self.trade_history.append(order)
        return order

    def create_limit_order(self, symbol: str, side: str, amount: float, price: float,
                           params: dict = None, post_only: bool = False) -> Dict:
        self._simulate_latency()
        reject_reason = self._simulate_outcome()
        if reject_reason:
            self.order_id += 1
            return {
                'id': f"paper_{self.order_id}",
                'symbol': symbol,
                'side': side,
                'amount': amount,
                'price': price,
                'status': 'rejected',
                'timestamp': datetime.now().isoformat(),
                'reject_reason': reject_reason,
            }
        # Limit orders fill at limit price (simplified)
        self.order_id += 1
        order = {
            'id': f"paper_{self.order_id}",
            'symbol': symbol,
            'side': side,
            'amount': amount,
            'price': price,
            'status': 'open',
            'timestamp': datetime.now().isoformat(),
            'post_only': post_only,
        }
        self.orders[order['id']] = order
        self.trade_history.append(order)
        return order

    def create_best_bid_ask_limit_order(self, symbol: str, side: str, amount: float,
                                          post_only: bool = True, params: dict = None) -> Dict:
        """Place a post-only limit order at the best bid (buy) or best ask (sell)."""
        self._simulate_latency()
        reject_reason = self._simulate_outcome()
        if reject_reason:
            self.order_id += 1
            return {
                'id': f"paper_{self.order_id}",
                'symbol': symbol,
                'side': side,
                'amount': amount,
                'price': 0.0,
                'status': 'rejected',
                'timestamp': datetime.now().isoformat(),
                'reject_reason': reject_reason,
            }
        best_price = self._get_best_price(symbol, side)
        if best_price is None:
            self.order_id += 1
            return {
                'id': f"paper_{self.order_id}",
                'symbol': symbol,
                'side': side,
                'amount': amount,
                'price': 0.0,
                'status': 'rejected',
                'timestamp': datetime.now().isoformat(),
                'reject_reason': 'No orderbook price available',
            }
        return self.create_limit_order(symbol, side, amount, best_price,
                                       params=params, post_only=post_only)

    def _get_best_price(self, symbol: str, side: str):
        """Best bid for buys, best ask for sells from the public orderbook."""
        if self._current_public is None:
            return None
        orderbook = self.fetch_orderbook(symbol, 20)
        if not orderbook:
            return None
        if side in ('buy', 'long'):
            book = orderbook.get('bids') or []
        else:
            book = orderbook.get('asks') or []
        if not book:
            return None
        try:
            return float(book[0][0])
        except (TypeError, IndexError, ValueError):
            return None

    def check_limit_fill(self, symbol: str, order_id: str, limit_price: float, side: str) -> Dict:
        """Adverse-selection fill model: fill only if price trades through the limit on the next bar."""
        self._simulate_latency()
        order = self.orders.get(order_id)
        if not order or order.get('status') != 'open':
            return order
        try:
            limit_price = float(limit_price)
        except (TypeError, ValueError):
            return order
        if not math.isfinite(limit_price) or limit_price <= 0:
            return order
        df = self.fetch_ohlcv(symbol, self.config.scalping.timeframe, 2)
        if df is None or len(df) < 2:
            return order
        cur = df.iloc[-1]
        try:
            high = float(cur['high'])
            low = float(cur['low'])
        except (KeyError, TypeError, ValueError):
            return order
        if not (math.isfinite(high) and math.isfinite(low)):
            return order
        # Price traded through the limit price during the bar.
        traded_through = (low <= limit_price <= high)
        if traded_through:
            try:
                leverage = float(getattr(self, '_requested_leverage', {}).get(symbol, 1.0))
            except (TypeError, ValueError):
                leverage = 1.0
            if not math.isfinite(leverage) or leverage < 1.0:
                leverage = 1.0
            amount = float(order.get('amount') or 0.0)
            notional = amount * limit_price
            order['status'] = 'filled'
            order['filled'] = order['amount']
            order['price'] = limit_price
            self.positions[symbol] = {
                'symbol': symbol,
                'side': 'long' if side in ('buy', 'long') else 'short',
                'contracts': order['amount'],
                'entryPrice': limit_price,
                'markPrice': limit_price,
                'notional': notional,
                'leverage': leverage,
                'margin': notional / leverage if leverage else notional,
                'timestamp': datetime.now().isoformat(),
            }
            self.trade_history.append(order)
        return order

    def create_stop_loss(self, symbol: str, side: str, amount: float, stop_price: float) -> Dict:
        self._simulate_latency()
        reject_reason = self._simulate_outcome()
        if reject_reason:
            self.order_id += 1
            return {
                'id': f"paper_{self.order_id}",
                'symbol': symbol,
                'side': side,
                'amount': amount,
                'stopPrice': stop_price,
                'status': 'rejected',
                'timestamp': datetime.now().isoformat(),
                'reject_reason': reject_reason,
            }
        self.order_id += 1
        order = {
            'id': f"paper_{self.order_id}",
            'symbol': symbol,
            'side': side,
            'amount': amount,
            'stopPrice': stop_price,
            'status': 'open',
            'timestamp': datetime.now().isoformat(),
            'reduceOnly': True,
        }
        self.orders[order['id']] = order
        self.trade_history.append(order)
        return order

    def close_position(self, symbol: str, exit_price: float,
                       apply_slippage: bool = True) -> Optional[float]:
        self._simulate_latency()
        pos = self.positions.pop(symbol, None)
        if not pos:
            return None
        entry = pos['entryPrice']
        amt = pos['contracts']
        side = pos['side']
        # Bot-managed closes already charge slippage explicitly, so they pass
        # apply_slippage=False to avoid charging it twice.
        if apply_slippage:
            exit_price = self._simulate_slippage(
                exit_price, 'sell' if side == 'long' else 'buy')
        pnl = (exit_price - entry) * amt if side == 'long' else (entry - exit_price) * amt
        if self._balance_source is None:
            self.balance += pnl
        return pnl

    def cancel_all_orders(self, symbol: str):
        self._simulate_latency()
        to_cancel = [k for k,v in self.orders.items() if v.get('symbol') == symbol]
        self.orders = {k: v for k, v in self.orders.items() if v.get('symbol') != symbol}
        return len(to_cancel)

    def cancel_entry_orders(self):
        """Cancel all open simulated entries while retaining reduce-only orders."""
        cancelled = 0
        for order_id, order in list(self.orders.items()):
            if order.get('status') == 'open' and not order.get('reduceOnly'):
                order['status'] = 'cancelled'
                self.orders.pop(order_id, None)
                cancelled += 1
        return cancelled

    def get_order(self, order_id: str) -> Optional[Dict]:
        return self.orders.get(order_id)

    def get_orders(self, symbol: Optional[str] = None) -> List[Dict]:
        if symbol:
            return [o for o in self.orders.values() if o.get('symbol') == symbol]
        return list(self.orders.values())

    def _futures_scan_candidates(self, tickers, exclude_set, min_volume):
        """Linear USDT futures the paper engine could actually open, by 24h volume.

        A symbol qualifies when it is an active linear USDT swap with at least
        ``min_volume`` of 24h quote volume, is not excluded, and its minimum order
        (``limits.amount.min`` x contractSize x last price, or ``limits.cost.min``
        if larger) fits the engine's notional cap (equity x max_position_size_pct).
        That is the same arithmetic ``create_market_order`` uses to reject entries.
        """
        metadata = getattr(self, '_market_metadata', None)
        if not isinstance(metadata, dict) or not metadata:
            logger.warning("Futures scan skipped: public market metadata is unavailable")
            return []
        excluded_bases = {s.split('/')[0] for s in exclude_set if '/' in s}
        excluded_bases.update({'USDC', 'USDG', 'USDEX', 'TUSD', 'BUSD', 'FDUSD',
                               'USDP', 'DAI', 'USD1', 'RLUSD', 'AEUR', 'EURI'})
        try:
            max_notional = (float(self.balance) *
                            float(getattr(self.config.risk, 'max_position_size_pct', 1.0)))
        except (TypeError, ValueError, AttributeError):
            logger.warning("Futures scan skipped: cannot determine the notional cap")
            return []
        if not math.isfinite(max_notional) or max_notional <= 0:
            return []
        rows = []
        for sym, t in tickers.items():
            market = metadata.get(sym)
            if not sym.endswith('/USDT:USDT') or not isinstance(market, dict):
                continue
            if not (market.get('swap') and market.get('linear')) or market.get('active') is False:
                continue
            if sym in exclude_set or sym.split('/')[0] in excluded_bases:
                continue
            try:
                volume = float((t or {}).get('quoteVolume') or 0.0)
                price = float((t or {}).get('last') or (t or {}).get('close') or 0.0)
            except (TypeError, ValueError):
                continue
            if (not math.isfinite(volume) or not math.isfinite(price)
                    or price <= 0 or volume < min_volume):
                continue
            limits = market.get('limits') or {}
            needed = 0.0
            min_amount = self._min_amount_in_base_units(market, limits)
            if min_amount is not None:
                needed = min_amount * price
            min_cost = (limits.get('cost') or {}).get('min')
            if min_cost is not None:
                needed = max(needed, float(min_cost))
            if needed > max_notional + 1e-9:
                continue
            rows.append((sym, volume))
        rows.sort(key=lambda x: x[1], reverse=True)
        return rows

    def fetch_active_symbols(self, limit: int = 50, min_volume: float = 5_000_000.0,
                             exclude: Optional[List[str]] = None) -> List[str]:
        """Fetch active pairs ranked by 24h trading volume for Paper trading.

        Spot (``BASE/USDT``) behaviour is unchanged. When the pinned exchange lists
        linear USDT futures (``BASE/USDT:USDT``) they are scanned instead, filtered
        to coins whose minimum order fits the notional cap, and there is no spot
        fallback: an empty result means "keep the configured symbols".
        """
        exclude_set = set(exclude or [
            'USDC/USDT', 'TUSD/USDT', 'BUSD/USDT', 'FDUSD/USDT', 'USDP/USDT',
            'EUR/USDT', 'USD1/USDT', 'DAI/USDT', 'USTC/USDT', 'RLUSD/USDT',
            'AEUR/USDT', 'EURI/USDT'
        ])
        tries = []
        if self._current_public is not None:
            tries.append(self._current_public)
        for ex in self._public_exchanges:
            if ex not in tries:
                tries.append(ex)

        futures_seen = False
        for ex in tries:
            try:
                tickers = ex.fetch_tickers()
                if any(isinstance(s, str) and s.endswith('/USDT:USDT') for s in tickers):
                    futures_seen = True
                    rows = self._futures_scan_candidates(tickers, exclude_set, min_volume)
                    symbols = [s[0] for s in rows[:limit]]
                    if symbols:
                        logger.info(f"Dynamically discovered {len(symbols)} futures coins from "
                                    f"{getattr(ex, 'id', 'exchange')} ({len(rows)} eligible)")
                        return symbols
                    continue
                valid = []
                for sym, t in tickers.items():
                    if not sym.endswith('/USDT') or sym in exclude_set:
                        continue
                    vol = t.get('quoteVolume', 0) or 0
                    if vol >= min_volume:
                        valid.append((sym, vol))
                valid.sort(key=lambda x: x[1], reverse=True)
                symbols = [s[0] for s in valid[:limit]]
                if symbols:
                    logger.info(f"Dynamically discovered {len(symbols)} active coins from {getattr(ex, 'id', 'exchange')}")
                    return symbols
            except Exception as e:
                logger.warning(f"Error fetching active symbols from {getattr(ex, 'id', 'exchange')}: {e}")
                continue

        if futures_seen:
            logger.warning("Futures scan found no eligible coins; keeping the configured symbols")
            return []
        return ['BTC/USDT', 'ETH/USDT', 'SOL/USDT']

