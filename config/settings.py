"""
Unified Crypto Scalping & Mean-Reversion Bot - Settings
Fuses Freqtrade, Hummingbot, Passivbot, Jesse AI, and the Takashi Kotegawa (BNF) Disparity Strategy.
"""
from dataclasses import dataclass, field
from typing import List, Optional
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass
class ExchangeConfig:
    name: str = os.getenv("EXCHANGE_NAME", "binance")
    api_key: str = field(default_factory=lambda: os.getenv("API_KEY", ""), repr=False)
    api_secret: str = field(default_factory=lambda: os.getenv("API_SECRET", ""), repr=False)
    testnet: bool = True
    demo: bool = os.getenv("DEMO", "false").lower() == "true"
    rate_limit: int = 1200
    api_passphrase: str = field(default_factory=lambda: os.getenv("API_PASSPHRASE", ""), repr=False)


@dataclass
class ScalpingConfig:
    symbols: List[str] = field(default_factory=lambda: ["BTC/USDT", "ETH/USDT", "SOL/USDT"])
    scan_all_coins: bool = True           # Dynamically scan & trade all liquid coins on exchange
    max_symbols_to_scan: int = 10         # Number of liquid USDT pairs to analyze
    min_24h_volume_usd: float = 3_000_000.0 # Only trade pairs with >= $3M 24h volume
    exclude_coins: List[str] = field(default_factory=lambda: [
        'USDC/USDT', 'TUSD/USDT', 'BUSD/USDT', 'FDUSD/USDT', 'USDP/USDT',
        'EUR/USDT', 'USD1/USDT', 'DAI/USDT', 'USTC/USDT', 'RLUSD/USDT',
        'AEUR/USDT', 'EURI/USDT', 'PEPE/USDT'
    ])
    parallel_workers: int = 10            # Multi-threaded scanning for low latency on server
    timeframe: str = "5m"
    higher_timeframe: str = "15m"
    initial_capital: float = 1000.0
    risk_per_trade: float = 0.01          # 1% risk per trade
    max_positions: int = 5                # Up to 5 concurrent positions across the entire universe
    leverage: int = 1                     # 1x for cash/BNF discipline, up to 5x-20x for scalping
    take_profit_pct: float = 0.005        # 0.5% default fallback
    stop_loss_pct: float = 0.004          # 0.4% default fallback
    max_hold_cycles: int = 720            # 720 cycles * 5s = 60 minutes (12x 5m candles, prevents premature exit)
    trailing_stop: bool = True
    trailing_stop_pct: float = 0.003      # 0.3% trailing distance
    use_grid: bool = True
    cooldown_seconds: int = 10


@dataclass
class StrategyConfig:
    active_strategy: str = "ema_rsi_atr"     # combined, kairi_disparity, crypto_laggard, ema_rsi_atr, momentum_scalper, grid_scalper, orderbook_imbalance
    coinlobster_enabled: bool = field(
        default_factory=lambda: os.getenv("COINLOBSTER_ENABLED", "false").strip().lower()
        in {"1", "true", "yes", "on"})
    
    # EMA / Momentum parameters
    ema_fast: int = 8
    ema_medium: int = 21
    ema_slow: int = 55
    rsi_period: int = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    rsi_scalp_upper: float = 65.0
    rsi_scalp_lower: float = 35.0
    atr_period: int = 14
    atr_multiplier: float = 1.5
    min_atr_threshold: float = 0.0005
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    volume_sma_period: int = 20
    min_volume_multiplier: float = 1.2
    orderbook_depth: int = 20
    imbalance_threshold: float = 0.6

    # BNF 25-Period Disparity (Kairi-ritsu) Strategy
    disparity_period: int = 25
    disparity_panic_threshold: float = -5.0      # -5% dislocation for liquid crypto pairs on intraday
    disparity_stable_threshold: float = -3.5     # -3.5% for high-cap anchors (BTC/ETH)
    disparity_crash_threshold: float = -15.0     # -15% for systemic flash crashes
    disparity_tp_pct: float = 0.04               # +3% to +7% relief bounce target (4% default)
    disparity_sl_pct: float = 0.02               # 2% rigid stop loss (never average down)
    
    # BNF Sector Laggard Rotation (Junkan Busshoku)
    laggard_leader: str = "BTC/USDT"
    laggard_lookback: int = 5
    laggard_leader_surge: float = 0.015          # Leader surge > 1.5%
    laggard_peer_max_move: float = 0.003         # Peer unmoved < 0.3%

    # GRU Deep Learning Predictor
    use_gru_filter: bool = False           # Filters trades using pre-trained deep learning forecast
    gru_model_path: str = "models/crypto_gru_model.h5"
    gru_scaler_path: str = "models/crypto_gru_model_scaler.pkl"
    gru_lookback: int = 20


@dataclass
class RiskConfig:
    risk_per_trade: float = 0.01
    max_daily_loss_pct: float = 0.03
    max_drawdown_pct: float = 0.05
    max_consecutive_losses: int = 5
    daily_trade_limit: int = 500         # 500 trades/day (set to 0 for unlimited)
    pause_after_loss_streak: int = 300
    max_position_size_pct: float = 0.1
    max_position_per_symbol_pct: float = 0.15
    max_portfolio_heat_pct: float = 0.95
    max_open_positions: int = 3
    max_hold_time_minutes: float = 30.0
    reduce_size_on_loss: bool = True
    size_reduction_factor: float = 0.5
    # Volatility-adjusted position sizing
    vol_adjust_sizing: bool = True
    atr_multiplier_sizing: float = 2.0
    # Circuit breakers
    circuit_breaker_enabled: bool = True
    circuit_breaker_drawdown_pct: float = 0.02
    circuit_breaker_time_window_min: int = 15
    circuit_breaker_error_streak: int = 5
    # Trailing stop & breakeven (calibrated for 5m scalping)
    trailing_stop_enabled: bool = True
    trailing_stop_activation_pct: float = 0.0035   # Activate trailing at +0.35% profit
    trailing_stop_pct: float = 0.002               # Trail at 0.20% distance from peak
    breakeven_activation_pct: float = 0.002        # Move stop to breakeven at +0.20% profit
    round_trip_cost_pct: float = 0.0025            # Fee-adjusted breakeven offset (0.25%)
    # Restart-recovery sanity bands. They reject corrupt watermarks/stops while
    # still allowing legitimate large runs and trailing levels.
    recovery_price_band_pct: float = 0.25
    max_stop_distance_pct: float = 0.25


@dataclass
class AdaptiveLeverageConfig:
    """Paper-only portfolio margin and walk-forward evidence thresholds."""
    enabled: bool = False
    min_leverage: float = 1.0
    max_leverage: float = 3.0
    max_margin_allocation_pct: float = 0.50
    max_gross_exposure_pct: float = 1.50
    min_oos_trades: int = 100
    edge_small: float = 0.02
    edge_moderate: float = 0.05
    edge_strong: float = 0.08
    edge_exceptional: float = 0.12
    reduce_drawdown_pct: float = 0.02
    min_only_drawdown_pct: float = 0.04
    maintenance_margin_rate: float = 0.01
    history_window: int = 500
    requested_max_leverage: Optional[float] = None


@dataclass
class TrendSrSizingConfig:
    """Opt-in paper sizing for trend_sr_prob (--trend-sr-sizing). Off by default."""
    enabled: bool = False
    p_min: float = 0.65
    p_full: float = 0.70
    base_risk: float = 0.075
    max_risk: float = 0.10
    max_stop_risk_pct: float = 0.10
    lev_min: float = 15.0
    lev_max: float = 20.0
    liquidation_buffer: float = 0.003
    max_margin_allocation_pct: float = 0.40
    max_gross_exposure_pct: float = 8.0
    early_exit_r: float = 0.0   # 0 = off; >0 closes early once net PnL after costs >= this many R
    stagnation_hours: float = 0.0   # 0 = off; >0 closes a trade held this long that is still within +/- stagnation_band_r
    stagnation_band_r: float = 0.25


@dataclass
class ExecutionConfig:
    # Order retry
    max_order_retries: int = 3
    retry_backoff_base_ms: int = 500
    retry_backoff_max_ms: int = 5000
    # Slippage
    slippage_model_enabled: bool = True
    max_slippage_pct: float = 0.003          # reject if estimated slippage > 0.3%
    slippage_depth_levels: int = 10
    # Order flags
    post_only: bool = True                  # maker-only limit orders
    reduce_only_stops: bool = True           # stop-losses must be reduce-only
    # TWAP execution
    twap_enabled: bool = False
    twap_slices: int = 5
    twap_interval_sec: int = 30
    # Paper realism
    paper_latency_ms: int = 50
    paper_slippage_pct: float = 0.0005        # 0.1% simulated slippage
    paper_partial_fill_chance: float = 0.1   # 10% chance of partial fill
    paper_reject_chance: float = 0.02        # 2% chance of order rejection
    # Entry mode: "market" (taker) or "maker" (post-only limit at best bid/ask)
    entry_mode: str = "market"
    # Maker order timeout (seconds) before cancelling unfilled limit
    maker_cancel_seconds: int = 30
    cost_safety_buffer_pct: float = 0.0002
    minimum_expected_net_reward_pct: float = 0.0002




@dataclass
class BacktestConfig:
    """Backtest execution costs and funding parameters.
    Fees are expressed as a fraction of notional (e.g. 0.0004 = 0.04%).
    """
    initial_balance: float = 1000.0
    maker_fee: float = 0.0004      # 0.04% maker (limit orders)
    taker_fee: float = 0.0006      # 0.06% taker (market orders)
    slippage: float = 0.0005       # 0.05% simulated slippage
    funding_rate: float = 0.0      # per-8h funding rate (0 = disabled)
    # Maker-fill queue model: a post-only limit only fills if the next bar trades
    # THROUGH the limit by at least this fraction (0.0001 = 1 bp). A modelling
    # assumption, not a measured fill rate: measure the real one in paper/live.
    maker_penetration: float = 0.0001
    # Resting take-profit orders pay the selected role; protective stops are taker.
    tp_fee_role: str = "taker"


@dataclass
class BotConfig:
    exchange: ExchangeConfig = field(default_factory=ExchangeConfig)
    scalping: ScalpingConfig = field(default_factory=ScalpingConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    adaptive_leverage: AdaptiveLeverageConfig = field(default_factory=AdaptiveLeverageConfig)
    trend_sr_sizing: TrendSrSizingConfig = field(default_factory=TrendSrSizingConfig)
    portfolio_profit_target_pct: float = 70.0
    portfolio_profit_target_enabled: bool = True
    paper_session_id: str | None = None
    strategy_names: Optional[List[str]] = None
    timeframes: List[str] = field(default_factory=lambda: ["5m"])
    exchange_timeframes: List[str] = field(default_factory=list)
    timeframe_warnings: List[str] = field(default_factory=list)
    min_timeframe_confirmations: int = 0
    market_type: str = "spot"
    market_leverage_evidence: bool = False
    log_level: str = "INFO"
    log_file: str = "logs/bot.log"
    mode: str = "paper"

