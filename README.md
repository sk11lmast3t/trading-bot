# Unified Crypto Scalper

Python software for cryptocurrency strategy research, historical simulation, and a paper-trading bot. The current research focus is `trend_sr_prob`, a five-minute strategy that combines daily direction, higher-timeframe trend and structure, support/resistance, price-event confirmation, and a fitted probability model.

## Current status

`trend_sr_prob` is opt-in and paper-only. The default strategy remains `ema_rsi_atr`. The project contains a live execution mode, but live trading has not been independently certified. Passing tests does not establish a trading edge or safety with real funds.

Research histories and risk assumptions include KuCoin Futures data, but the runtime exchange setting defaults to CCXT `binance`; set the exchange explicitly if a different venue is intended. Paper mode can still request public market data. A private exchange key is not required for the usual paper workflow.

## Features and implementation status

| Status | Capabilities |
|---|---|
| Implemented | Existing EMA/RSI/ATR and other registered strategies; paper exchange; order and position management; stops, targets, trailing and breakeven logic; cost-aware backtester; coverage and HOLD diagnostics; local SQLite state; side-aware linear PnL and paper liquidation estimates. |
| Partially implemented | `trend_sr_prob` completed-bar multi-timeframe context, support/resistance and 5m event/volume gates; disabled-by-default CoinLobster radar analytics; research splits and snapshot validation; Evolve candidate evaluation and promotion checks; local feedback outbox. Authenticated CoinLobster Free access and its response schema remain unverified. |
| Experimental / research only | Probability-based strategy and sizing, candidate generation/evaluation, flow scoring from supplied observations, replay liquidation and portfolio accounting, adaptive leverage research. Experimental paths are not evidence of profitability. |
| Not implemented as an operational integration | A configured KuCoin whale feed, blockchain wallet tracking, receiver-side feedback deduplication, exchange-exact liquidation, sealed holdout access, and an independently validated live strategy. |
| Requires external provider or credentials | Private live orders require exchange credentials and explicit live confirmation. Optional LLM candidate generation requires an OpenAI-compatible endpoint and credentials. Public exchange data needs network access but not private credentials. |

## Strategy decision path

The paper-only `trend_sr_prob` decision path is:

1. `main.py` fetches candles, discards the current unfinished candle, calculates common indicators, and calls `TrendSrProbStrategy.analyze_for_symbol`.
2. `core/trend_sr_live.py` checks the 5m history and asks `core/htf_context.py` for strict completed 1h, 4h, and 1d bars. Gaps, incomplete bars, invalid OHLCV, or stale input cause a HOLD.
3. The strategy passes those validated higher-timeframe frames into `core/trend_sr_prob.py`. That module evaluates daily direction, 4h regime, 1h structure and zones, then looks for a completed 5m sweep/reclaim or breakout with a separate volume threshold. It does not append synthetic future candles or simulate future outcomes for this paper decision.
4. A fitted model estimates target-first probability. The strategy applies probability and expected-value gates using an estimated non-target outcome. If data, model, probability, or expected value fails a gate, it returns HOLD with a diagnostic reason.
5. For a candidate order, `main.py` checks a recent top-of-book price and stop/target geometry. A quoted price is a reference check, not a guaranteed fill; displayed size, queue position, latency, impact, and partial execution can differ.
6. The standard paper execution and risk paths handle sizing, order simulation, stops, targets, accounting, and portfolio checks. `trend_sr_sizing` is separately opt-in.

The default model feature for flow remains neutral unless a compatible model is explicitly trained. The optional runtime flow gate is not a default feed and does not make a volume proxy equivalent to observed whale trades.

## Whale and market-flow information

The code separates these kinds of information:

- **Large executed trades:** trade records with exchange-reported side and size. A trade is an execution; it does not identify the trader or wallet behind it.
- **Aggressor-side flow:** buy- versus sell-initiated executed notional over a defined time window. The provider must define how the exchange's trade-side field is interpreted.
- **Order-book depth:** bid and ask quantity at a stated depth and timestamp. It is a changing snapshot, not a fill guarantee or a measure of executed demand.
- **Open interest:** aggregate outstanding contract exposure. A change does not identify whether new positions are LONG or SHORT.
- **Funding:** a periodic payment rate and timing. Funding can be contextual information; its sign alone is not a directional position signal.
- **Blockchain transfers:** asset movement between addresses. A transfer does not prove an exchange deposit, a trade, or a LONG/SHORT position.

`core.market_flow.MarketFlowProvider` scores supplied fresh execution and depth observations only when they meet its validation rules and agree directionally. `core.whale_flow.VolumeShockWhaleProvider` and `core.trend_sr_whale_proxy.VolumeShockWhaleFlow` are explicitly offline volume-shock proxies; they are not wallet tracking or verified whale trades. A volume spike alone is not a whale observation.

KuCoin documents public Futures recent trade history (up to 100 records), public part order books (20 or 100 levels), funding-rate endpoints, and open-interest endpoints. The repository has no configured adapter that converts these endpoints into validated time-window flow observations, and it does not fetch blockchain transfers. Historical coverage and retention differ by endpoint; current public observations cannot reconstruct a long historical flow series. No universal large-trade dollar threshold is used: research thresholds are configurable and must be selected per contract, unit, period, and market. See the [KuCoin Futures trade history](https://www.kucoin.com/docs-new/rest/futures-trading/market-data/get-trade-history), [part order book](https://www.kucoin.com/docs-new/rest/futures-trading/market-data/get-part-orderbook), [current funding](https://www.kucoin.com/docs-new/v2/rest/ua/get-current-funding), and [open interest](https://www.kucoin.com/docs-new/v2/rest/ua/get-futures-open-interest) documentation.

### Optional CoinLobster radar provider

`core/coinlobster_provider.py` implements the read-only CoinLobster whale-radar endpoint through the existing `WhaleFlowProvider` interface. It is disabled by default and is only constructed for the paper-only `trend_sr_prob` strategy when `COINLOBSTER_ENABLED=true`. The provider reads radar analytics; it does not treat rows as individual trades, does not infer wallet identity, and does not turn transfers, funding, open interest, or order-book data into executed buy/sell flow.

The only supported endpoint is `GET /whales/radar?window=4h` with Bearer authentication, or the separate keyless `GET /api/public/whale-radar?window=4h` when `COINLOBSTER_SOURCE=public` is explicitly selected. Authenticated radar is documented at 30 credits per request. The Free plan advertises 250 credits per month, refilled on the account billing date, with the whale feed one hour late and 12 hours of history. The keyless public endpoint is rate-limited by IP and hides some dollar amounts. It is not a substitute for historical event data. The initial `generatedAt` response was an integer with millisecond-sized epoch magnitude; the public docs do not specify its timestamp unit, so the parser accepts only that observed shape and rejects other timestamp forms. The authenticated Free-key response has not been observed in this workspace; an unexpected schema returns `malformed_response` and supplies no signal. No actual API key was available or requested. Consult the official [API reference](https://coinlobster.com/developers), [Free/Pro FAQ](https://coinlobster.com/faq), and [pricing](https://coinlobster.com/pricing) before changing endpoint, budget, or latency assumptions.

Configure these values in `.env` or the process environment:

```dotenv
COINLOBSTER_ENABLED=false
COINLOBSTER_SOURCE=api
COINLOBSTER_API_KEY=
COINLOBSTER_WINDOW=4h
COINLOBSTER_CREDIT_CEILING=250
COINLOBSTER_POLL_INTERVAL_SECONDS=3600
COINLOBSTER_MAX_AGE_SECONDS=7200
COINLOBSTER_BILLING_CYCLE_ID=
COINLOBSTER_BUDGET_PATH=

# Optional separate local-Qwen paper trade-review worker (no exchange/API key is used by this worker)
PAPER_REVIEW_MODEL=qwen3.5:2b-hermes-64k
PAPER_REVIEW_BASE_URL=http://127.0.0.1:11434
```

Set `COINLOBSTER_API_KEY` only in a local secret store or ignored `.env`; never put it in source, reports, command output, or test fixtures. If a key is exposed, revoke it in the CoinLobster account and create a replacement. `COINLOBSTER_SOURCE=public` sends no key and reserves zero credits. The authenticated radar path sends the key only as an HTTPS Bearer header and reserves the documented 30-credit request cost before sending. The local reservation ledger defaults under `%LOCALAPPDATA%\rea-coinlobster\credit-ledger.json` on Windows. It records endpoint, request time, status, and reserved credits without storing headers or response bodies. Timeouts and unknown outcomes remain reserved conservatively. `HTTP 402` permanently blocks that configured billing-cycle ID. The cycle ID is not auto-reset; update it manually only after confirming the account billing-date refill. The local ceiling can be lowered but cannot be raised above 250.

Requests use separate connect/read timeouts, at most two attempts for transient network, `429`, or `5xx` results, bounded exponential backoff, a 256 KiB body limit, JSON content-type/schema checks, and no redirects. `401`, `403`, and `402` are never retried. Identical global radar requests share a thread-safe in-memory cache using the configured polling interval. If the feature is enabled but credentials/data/coverage are missing or stale, the existing strategy flow gate returns HOLD. The provider does not write historical snapshots; replay cannot consume current responses as past data and rejects a snapshot generated after its decision time. The keyless response schema was observed once, but Free-key access, authenticated response shape, actual credit use, coverage, and latency have not been verified here. This integration does not establish a trading edge.

Run provider tests offline with:

```powershell
python -B -m pytest -q tests/test_coinlobster_provider.py
```

The tests use mocked HTTP responses. They make no CoinLobster calls and need no API key. To verify configuration without enabling trading, inspect the provider object under a test or use the test suite; no real API key or paid request is needed.

## Risk and accounting

- **Position sizing:** standard risk-manager sizing is active in the bot; adaptive leverage and `trend_sr_sizing` are opt-in paper features. The trend/SR plan uses stop distance, estimated costs, margin, exposure, and a modeled liquidation boundary.
- **Leverage:** defaults are conservative in the general configuration. Opt-in paper sizing has its own min/max settings. These are model inputs, not venue guarantees.
- **Stops and targets:** the bot supports protective stops and take-profits. Paper/replay OHLC logic uses a deterministic adverse-first policy for ambiguous touched exits; OHLC cannot prove the true intrabar order.
- **Trailing stop and breakeven:** configured through the risk settings and handled by the bot’s position-management loop. Replay coverage depends on the selected replay mode.
- **Fees, funding, and slippage:** backtests and paper accounting use configurable fractions and modeled fill rules. Funding may be disabled by default. Recorded costs are estimates unless based on actual fills.
- **Open positions and drawdown:** mark-to-market and completed-bar checks are available in accounting/replay paths. Missing marks should block the affected research sizing path, but marks are not continuous tick-level risk. Final open positions and intrabar extremes remain simulation limitations.
- **Liquidation:** D08 uses direction-aware linear-contract math and cost/funding assumptions. The estimate does not reproduce KuCoin’s maintenance tiers, contract rounding, mark/index behavior, exact funding settlement, liquidation fees, or execution engine. It is not an exchange liquidation quote.

## Hermes and local Evolve model

The repository does not contain or verify a Hermes runtime, Hermes MCP server, or Hermes attachment to an external folder. Those external VPS components were reported by the user but were not inspected from this workspace. Evolve has an optional local Ollama proposal adapter in its existing research workflow; it requires explicit invocation and is separate from trading execution. A proposal model is not a probability calibration model.

Paper trade closes create a content-hashed immutable SQLite snapshot and one idempotent local review job in the same database transaction. The optional Qwen worker reads a narrow snapshot whitelist, connects only to loopback Ollama, and has no exchange/order tools. Configure `PAPER_REVIEW_MODEL` and optionally `PAPER_REVIEW_BASE_URL`; run one queued review with `python -B -m core.trade_review_worker --once`, or run the separate worker with `python -B -m core.trade_review_worker`. Failed/ambiguous jobs remain visible in SQLite; delivery is not claimed exactly once at the model-call level. The worker is not started by the trading process, and Hermes/MCP integration is not implemented by this worker.

## Multi-timeframe paper strategy

The optional mtf_30m_trend_15m_setup_5m_entry strategy evaluates the completed 30-minute EMA trend, looks for a completed 15-minute pullback-and-recovery setup, then waits for a completed 5-minute EMA reclaim before proposing an entry. Its initial stop is 1.5 times 15-minute ATR and its target is 2R. It is selected explicitly in paper mode; it does not replace the default strategy or the existing trend_sr_prob model.

The returned 0.70 value is a fixed rule-ranking score, not a calibrated 70% win probability. It does not increase leverage. Existing portfolio, stop-risk, margin and exposure caps continue to govern the paper order. This strategy has regression tests for the three-stage gate and completed higher-timeframe aggregation, but it has not been trained or evaluated as a probability model and has no claim of profitability. Small Solana-token discovery remains a separate integration and is not supplied by this strategy.

`--trend-sr-sizing` is a separate opt-in for `trend_sr_prob`, whose setup confidence comes from its compatible model. It rejects model probabilities below 65%, maps 15x at 65% to 20x at 70%, and scales its stop-risk budget from 7.5% to 10% across that band. Its total portfolio margin cap is 40% of current equity, so it scales to $40 on $100 and $400 on $1,000. Wider stops, costs, existing exposure, and the estimated liquidation boundary can reduce size or reject a trade. This high-risk profile is paper-only; the normal 1% stop-risk profile remains in effect when the option is off. It does not apply to `mtf_30m_trend_15m_setup_5m_entry`, because that rule's 0.70 is not a calibrated probability. Config preview (does not start a run): `python main.py --mode paper --exchange kucoinfutures --strategy trend_sr_prob --timeframe 5m --symbols BTC/USDT ETH/USDT SOL/USDT --capital 100 --trend-sr-sizing --show-config`.

Two additional **research-only, paper-only** rules are available through the multi-strategy registry: `liquidity_sweep_reversal` and `breakout_retest_continuation`. They derive estimated 1h support/resistance zones from confirmed OHLCV swings and equal-level clusters, plus prior UTC day/week highs and lows only when the source bucket is complete. They use completed 4h regime and 15m setup context, and require a 5m entry confirmation. The sweep rule looks for a failed move through a zone; the breakout rule looks for an accepted breakout and retest. These are deterministic rules, not whale observations or calibrated probabilities. Their fixed 0.50 values are ranking scores. They do not configure leverage, and they have not been evaluated on independent historical partitions. They do not use on-chain flows, exchange trade prints, or actual resting stop data. The engines reject live-mode configuration.

`core/dual_probability.py` provides an offline research API for separate engine/direction logistic models with chronological training, calibration, a purged search tail and frozen validation evaluation. Input rows must carry pre-entry feature timestamps and post-entry target/stop outcome labels. LLM hypothesis records are rejected. This module is not connected to paper sizing: there are no qualifying historical samples or validation results for the new engines, so their trade score remains a fixed ranking value and leverage remains governed by existing caps.

When the single-strategy MTF path returns HOLD, `strategy_skip_reasons` records its gate reason in the decision CSV. The multi-strategy engine keeps the reason with the strategy/timeframe label. This makes skipped setups inspectable; it does not relax any entry gate.

Preview a $100, 1x-cap paper configuration without starting a run: python main.py --mode paper --exchange kucoin --strategy mtf_30m_trend_15m_setup_5m_entry --timeframe 5m --symbols BTC/USDT ETH/USDT SOL/USDT --capital 100 --max-leverage 1 --show-config

Verify CLI symbol/config syntax with python main.py --help before starting a run. Keep portfolio capital and exposure limits explicit.

## Architecture map

### `core/`

- `exchange.py`: CCXT connector and paper exchange, public candle/order-book access, paper order simulation.
- `strategies.py`, `strategy_engine.py`, `indicators.py`: strategy definitions, registry, timeframe/entry gates, shared indicators.
- `liquidity_engines.py`: separate experimental sweep/reversal and breakout/retest research rules, built from confirmed OHLCV swing zones.
- `dual_probability.py`: offline, chronological engine/direction-specific target-first calibration; not wired to execution or leverage.
- `trend_sr_prob.py`: strategy features, event/zone logic, linear PnL, trade outcome simulation, probability model, and research portfolio simulator.
- `trend_sr_live.py`: paper-only model loading, strict input bridge, current setup, executable quote checks, and HOLD diagnostics.
- `htf_context.py`: strict completed-candle 1h/4h/1d aggregation from 5m data; the `trend_sr_prob` paper path consumes its frames.
- `trend_sr_sizing.py`, `replay_accounting.py`, `adaptive_leverage.py`: paper/research sizing, isolated liquidation estimates, funding, marks, and exposure calculations.
- `fills.py`, `risk_manager.py`: shared stop/target fill helpers and bot risk/position management.
- `data_coverage.py`, `research_data.py`, `research_provenance.py`: historical coverage, chronological windows, snapshots, and new research metadata.
- `market_flow.py`, `whale_flow.py`, `coinlobster_provider.py`, `trend_sr_whale_proxy.py`: typed supplied market observations, optional disabled CoinLobster radar analytics, and explicitly labeled offline proxies; no default live feed.
- `feedback_outbox.py`: local locked journal and ambiguous-delivery handling; no production sender is configured.
- `trade_review_worker.py`: separate loopback-only Ollama worker for immutable paper-trade snapshots; never imported by the execution path.
- `hold_diagnostics.py`: offline summaries of recorded HOLD/skip outcomes.
- `backtester.py`, `walk_forward.py`: generic exploratory frame/cache interfaces plus validated formal entry points.
- `state.py`: SQLite positions/trades plus immutable trade snapshots and idempotent review jobs.

### `evolve/`

Candidate proposal, source checks, frozen calendar splits and validation gates, worker-process evaluation, holdout ledger, and paper-only promotion registry. Candidate execution is screened and run in a separate network-disabled child process, but it is **not** an OS-level sandbox: the local user/process can still access local files. Search and validation inputs are partition-clipped, while complete local histories remain readable. Do not treat local holdout as sealed.

Formal model evaluation, candidate evaluation, holdout, and promotion use coverage-validated research histories. Promotion rechecks that the validated history fingerprint still matches the candidate's bound holdout. The baseline and parity reports accept eligible raw-history windows for exploratory diagnostics; their output is explicitly labeled and is not formal validation or holdout evidence. Generic `Backtester.run`, `DataDownloader.load`, and walk-forward frame/cache methods are exploratory APIs; use their validated entry points for formal evidence.

### `scripts/`

Offline data coverage and HOLD reports; training and trend/SR research; paper-exit replay; parity/baseline/journal reports; and a history fetcher. `fetch_trend_sr_history.py` and the generic downloader can contact public exchange endpoints. Training, replay, coverage, and diagnostics use local files unless their command says otherwise.

### `tests/`

Crypto-bot unit, regression, accounting, strategy, replay, coverage, and Evolve tests.

### `day_trading/` and `day-trader-tests/`

A separate day-trading skills package and its older duplicate test tree. `day_trading/tests/` is the current package test tree. Both test trees remain discoverable; they are independent from crypto-bot functionality and are run as separate test items by root pytest.

## Installation on Windows

Python 3.10 or newer is required by the project syntax and dependencies. The active review environment used Python 3.14; that alone is not a support guarantee for every optional dependency.

```powershell
cd C:\path\to\phase5-review-322804d679
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use an installed Python version compatible with the pinned/available TensorFlow wheel on your machine; TensorFlow is an optional dependency for the GRU path, not for the trend/SR research tests. `requirements.txt` also installs CCXT, pandas, NumPy, requests, python-dotenv, rich, scikit-learn, joblib, websockets, Streamlit, and mplfinance.

For local environment values, inspect `.env.example`. It contains placeholders for `API_KEY`, `API_SECRET`, `API_PASSPHRASE`, `TELEGRAM_BOT_TOKEN`, and `TELEGRAM_CHAT_ID`; Telegram notifications are not implemented here. Do not put real credentials in source, test fixtures, reports, or command history. Paper trading does not require private keys.

## Configuration

Defaults are in `config/settings.py`. The main dataclasses and notable defaults are:

| Group | Selected defaults |
|---|---|
| Exchange | `name="binance"`, `testnet=True`, `demo=False`, rate limit 1200; credentials empty unless environment values are supplied. |
| Scalping | `BTC/USDT`, `ETH/USDT`, `SOL/USDT`; scan-all on; 5m timeframe; $1,000 initial capital; 1% nominal trade risk; one-times leverage. |
| Strategy | `active_strategy="ema_rsi_atr"`; GRU filter off. |
| Risk | 1% risk per trade; 3% daily loss; 5% drawdown; 5 consecutive losses; 3 open positions; 30-minute hold cap; trailing and breakeven enabled. |
| Adaptive leverage | Disabled; 1x–3x when explicitly enabled; 100 minimum historical OOS trades. |
| Trend/SR sizing | Disabled unless explicitly selected for `trend_sr_prob`; 7.5% base stop-risk rising to 10% at high model probability, 15x–20x probability-scaled leverage, and up to 40% portfolio margin with a 0.3% liquidation buffer. Paper-only and intentionally high-risk. |
| Execution | Market entry default; maker-only default flag; max estimated slippage 0.3%; paper partial/rejection chances are simulation settings. |
| Backtest | 0.04% maker, 0.06% taker, 0.05% slippage, zero funding by default. |
| Bot mode | `paper` by default; `timeframes=["5m"]`; optional strategy/timeframe selections are in `BotConfig`. |

Complete dataclass defaults are defined in `config/settings.py`; the fields omitted from the first table are listed here by group. Environment-backed credential fields are described by their variable name and empty fallback only; this README never prints runtime secret values.

| Config group | Fields and defaults |
|---|---|
| `ExchangeConfig` | `name="binance"`; `api_key=API_KEY or ""`; `api_secret=API_SECRET or ""`; `testnet=True`; `demo=DEMO == "true"`; `rate_limit=1200`; `api_passphrase=API_PASSPHRASE or ""`. |
| `ScalpingConfig` | `symbols=[BTC/USDT, ETH/USDT, SOL/USDT]`; `scan_all_coins=True`; `max_symbols_to_scan=10`; `min_24h_volume_usd=3000000`; `exclude_coins` is the stablecoin/fiat list in `settings.py`; `parallel_workers=10`; `timeframe="5m"`; `higher_timeframe="15m"`; `initial_capital=1000`; `risk_per_trade=.01`; `max_positions=5`; `leverage=1`; `take_profit_pct=.005`; `stop_loss_pct=.004`; `max_hold_cycles=720`; `trailing_stop=True`; `trailing_stop_pct=.003`; `use_grid=True`; `cooldown_seconds=10`. |
| `StrategyConfig` | `active_strategy="ema_rsi_atr"`; EMA `8/21/55`; RSI period `14`, overbought `70`, oversold `30`, scalp bounds `65/35`; ATR period `14`, multiplier `1.5`, minimum threshold `.0005`; MACD `12/26/9`; Bollinger period `20`, std `2`; volume SMA `20`, multiplier `1.2`; order-book depth `20`, imbalance threshold `.6`; disparity period `25`, panic/stable/crash `-5/-3.5/-15`, TP `.04`, SL `.02`; laggard leader `BTC/USDT`, lookback `5`, leader surge `.015`, peer max move `.003`; GRU off, model/scaler paths under `models/`, lookback `20`. |
| `RiskConfig` | risk `.01`; daily loss `.03`; drawdown `.05`; consecutive losses `5`; daily trades `500`; pause-after-loss streak `300`; max position `.10`, per-symbol `.15`, portfolio heat `.95`, open positions `3`; hold `30` minutes; reduce-on-loss `True`, factor `.5`; volatility sizing on, ATR sizing multiplier `2`; circuit breaker on, drawdown `.02`, window `15` minutes, error streak `5`; trailing on, activation `.0035`, distance `.002`; breakeven `.002`; round-trip cost `.0025`; recovery band `.25`; max stop distance `.25`. |
| `AdaptiveLeverageConfig` | off; min/max `1/3`; margin allocation `.50`; gross exposure `1.50`; min OOS trades `100`; edge thresholds `.02/.05/.08/.12`; reduce/min-only drawdown `.02/.04`; maintenance `.01`; history window `500`; requested maximum unset. |
| `TrendSrSizingConfig` | off; p-min/full `.45/.75`; base/max risk `.0025/.01`; leverage min/max `7/30`; liquidation buffer `.003`; margin allocation `.50`; gross cap `1.0`; early-exit R `0`; stagnation hours `0`; stagnation band `.25R`. |
| `ExecutionConfig` | retries `3`; backoff `500–5000ms`; slippage model on, max `.003`, depth `10`; post-only and reduce-only stops on; TWAP off, `5` slices, `30s`; paper latency `50ms`, slippage `.0005`, partial fill `.1`, reject `.02`; entry mode `"market"`; maker cancel `30s`; cost buffer `.0002`; minimum expected net reward `.0002`. |
| `BacktestConfig` | balance `1000`; maker/taker fee `.0004/.0006`; slippage `.0005`; funding `0`; maker penetration `.0001`; TP fee role `"taker"`. |
| `BotConfig` | portfolio target `70%` and enabled; paper session ID unset; strategy names unset; timeframes `["5m"]`; exchange timeframes/warnings empty; minimum confirmations `0`; market type `"spot"`; market leverage evidence off; log level `"INFO"`; log file `"logs/bot.log"`; mode `"paper"`. |

`python main.py paper --show-config` prints resolved configuration. It does not start the trading loop. CLI flags can override only a subset of these fields; inspect `python main.py --help` for the exact current overrides.

## Running commands

### Help and paper mode

```powershell
python main.py --help
python main.py paper --help
python main.py paper --show-config
python main.py paper --strategy ema_rsi_atr --symbols BTC/USDT ETH/USDT --max-cycles 5
python main.py paper --strategy trend_sr_prob --symbols BTC/USDT --timeframe 5m --hold-minutes 4320 --max-cycles 5
```

Paper mode may connect to public market-data endpoints. The selected exchange name is configurable. The trend/SR strategy requires a separately trained compatible model and sufficient recent 5m data; otherwise it fails closed or returns HOLD.

### Commands that can access an exchange

- `python main.py paper ...` can fetch public market data and simulate orders.
- `python main.py live ...` can submit real exchange orders when live confirmation and private credentials are configured. **Do not run this as a test command.** Live readiness is not certified.
- `python scripts/fetch_trend_sr_history.py ...` and `python scripts/download_data.py ...` can fetch public historical data.

The live CLI has an explicit `CONFIRM_LIVE=YES` guard in addition to live mode. This guard is not a safety certification.

### Local research and reports

```powershell
python scripts/coverage_report.py --help
python scripts/coverage_report.py --data data_kucoin
python scripts/hold_funnel_report.py --help
python scripts/hold_funnel_report.py --decisions logs/decisions.csv
python scripts/train_trend_sr_prob.py --help
python scripts/train_trend_sr_prob.py --data data_kucoin --out models/trend_sr_prob_experiment.json
python scripts/research_trend_sr_prob.py --help
python scripts/research_trend_sr_prob.py --data data_kucoin
python scripts/research_trend_sr_leverage.py --help
python scripts/replay_paper_exits.py --help
python -m evolve --help
```

Training refuses to overwrite an existing output and uses search data only. Prefer a fresh temporary output path for experiments:

```powershell
$modelOut = Join-Path $env:TEMP ("trend-sr-model-" + [guid]::NewGuid().ToString("N") + ".json")
python scripts/train_trend_sr_prob.py --data data_kucoin --out $modelOut
```

Research and replay scripts validate their inputs and have output-path rules; read each `--help` and module docstring before running a command that writes reports or fetches data. The Evolve `cycle` can call a configured LLM endpoint; `holdout` reads the local holdout partition; `promote` writes the local paper candidate registry. None of these commands performs a production deployment.

## Testing

Pytest configuration now discovers the crypto suite and both day-trading test trees. Run commands from the repository root. Temporary directories should be unique and under `%TEMP%`:

For an offline run, create a temporary bootstrap and guarded pytest runner outside the repository. This disables sockets and dotenv and redirects SQLite state before tests import the application:

```powershell
$offline = Join-Path $env:TEMP ("bot-offline-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $offline | Out-Null
$env:BOT_TEST_DIR = $offline
$env:PYTHON_DOTENV_DISABLED = "1"
@'
import os, socket
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
def denied(*args, **kwargs):
    raise RuntimeError("network disabled for offline tests")
socket.socket.connect = denied
socket.socket.connect_ex = denied
socket.create_connection = denied
socket.getaddrinfo = denied
import core.state
core.state.set_database(os.path.join(os.environ["BOT_TEST_DIR"], "paper.db"))
'@ | Set-Content -LiteralPath (Join-Path $offline "sitecustomize.py") -Encoding utf8
$env:PYTHONPATH = "$offline;$PWD"
$runner = Join-Path $offline "run_tests.py"
@'
import os, sys, pytest
if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", "--basetemp",
                                  os.environ["BOT_TEST_BASE"], "--tb=short", *sys.argv[1:]]))
'@ | Set-Content -LiteralPath $runner -Encoding utf8
$env:BOT_TEST_BASE = Join-Path $offline ([guid]::NewGuid().ToString("N"))
python -B $runner .
```

Run the same command with a new `$env:BOT_TEST_BASE` and each of `tests`, `day_trading/tests`, and `day-trader-tests` to retain separate suite results. The root `.` run collects all configured suites. The runner guard prevents Windows multiprocessing tests from recursively starting another pytest run. No test command should use production credentials or live mode.

For the final source checks:

```powershell
python -B -m compileall -q core evolve scripts tests day_trading day-trader-tests main.py
git diff --check
```

Focused regressions include `tests/test_d08_liquidation.py`, `tests/test_d09_linear_pnl.py`, `tests/test_trend_sr_live.py`, `tests/test_htf_context.py`, `tests/test_replay_accounting.py`, `tests/test_replay_accounting_integration.py`, `tests/test_feedback_outbox.py`, `tests/test_data_coverage.py`, and `tests/test_phase5_consumer_gates.py`.

## Research integrity

Formal training and selected research consumers use chronological calendar-month search, validation, and holdout partitions; validated consumers load snapshots, check coverage, and clip partition rows. Warmup rows precede the requested window. Search and validation callers do not receive holdout rows through `load_partition`.

These are application-level controls, not a security boundary. The local process can read complete history files; generic frame/cache APIs remain exploratory and can be called without validated provenance. Candidate source checks run in a subprocess with a restricted environment, not a hermetic OS sandbox. Evolve's stage binding covers source and dataset hashes plus fees, slippage, hold duration, stress assumptions, direction filter, and candidate constraints. Candidate/data/config records are local files, not signed execution attestations. Never treat an exploratory result or a mutable ledger entry as sealed independent evidence.

New model metadata records source/data hashes, parameters, costs, seed field, training window, and Python/NumPy/pandas versions. Historical reports do not have complete preserved data, model, trades, settings, or environment bundles, so their exact results cannot be reconstructed from this repository state. Future formal output should archive exact source/data/model/config/environment identity and trade-level outcomes.

## Known limitations

- No fresh independent out-of-sample study or side-specific calibration evidence establishes LONG/SHORT probability calibration, expected value, uncertainty, or profitability.
- No production KuCoin public-trade/depth adapter supplies validated flow observations. Funding and open interest are context, not directional labels; wallet transfers are not position evidence.
- Paper quote checks do not guarantee execution, size, queue priority, latency, impact, or partial-fill outcomes.
- Liquidation, maintenance tiers, contract rounding, funding settlement, and stop/liquidation execution do not match a verified exchange engine contract.
- OHLC cannot resolve intrabar event order or tick-level drawdown. Missing/stale marks restrict reliable risk conclusions.
- Holdout is not sealed from the local user/process. Candidate code is not OS-sandboxed. Generic research frame/cache entry points are exploratory.
- Evolve’s trial adjustment and day-block resampling do not remove all serial dependence, researcher selection, or unrecorded trials.
- Feedback journal state is local. Ambiguous delivery is not retried automatically, but receiver-side idempotency and reconciliation are not provided; exactly-once delivery is not claimed.
- Historical research results are not fully reproducible without archived source, data, model, configuration, environment, and trade records.
- Pandas compatibility beyond the installed version and some optional dependency combinations are not covered by a version matrix.
- Root test discovery now includes three suites; duplicated day-trading tests remain separate items. Keep each suite’s result distinct in reports.

## Safety and project status

This is research and paper-trading software, not proof of profitability. Live trading is not certified. Exchange-specific liquidation equivalence is not established. Real whale feeds are not available unless a provider is explicitly configured and its observations verified. Passing tests proves only the tested software behavior under those fixtures and settings; it does not prove strategy performance or safety with funds.

| Area | Status |
|---|---|
| Phase 1 strategy and architecture | Partially complete; research logic exists, but probability evidence and flow integration remain incomplete. |
| Phase 2 accounting, diagnostics, coverage, and feedback | Implemented locally with delivery and exchange limitations. |
| Phase 3 independent corrections | Applied and locally tested; it does not establish whole-system readiness. |
| Phase 4 research correctness | Improved; paper/replay assumptions and holdout access remain limited. |
| Phase 5 consumer gates and reproducibility | Improved; generic exploratory APIs, local data access, and historical artifacts remain limitations. |
| Integration readiness | Requires human review; full repository tests and final independent verification are required after changes. |
| Production readiness | Not ready. |

No Phase 6 work is included here.
