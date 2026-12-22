# Unified Crypto Scalper

Python framework for crypto strategy research, paper trading, historical evaluation, and controlled live exchange execution. The repository also bundles a separate Claude Code day-trading skills package under [`day_trading/`](day_trading/).

> **Risk notice:** Crypto trading can lose money. Backtests, sample datasets, paper simulations, and historical reports are not guarantees of future or live results. Start in paper mode, review costs and risk settings, and never trade funds you cannot afford to lose.

This README describes the working tree as of **December 23, 2026**. Current snapshot facts:

- Paper mode is the default (`config/settings.py`: `mode = "paper"`).
- The default strategy is `ema_rsi_atr`, default timeframe is `5m`, and default symbols are `BTC/USDT`, `ETH/USDT`, and `SOL/USDT`.
- The evolution ledger (`evolve/ledger.jsonl`) contains 21 candidate records, all with verdict `failed`; the latest is `evolve_0021` (2026-12-04). No candidate has passed the frozen gates, and `config/paper_candidates.json` does not exist.
- Historical report files in `reports/` and `reports_smoke/` are snapshots tied to earlier datasets, settings, and code versions; they are not current performance claims.

## Repository layout

The repository has two independent projects:

- **Project A - Unified Crypto Scalper** (this README): entry points `main.py`, `run_backtest.py`, `app_dashboard.py`; source in `config/`, `core/`, `evolve/`, `strategies/candidates/`, `scripts/`, `degen/`; runtime outputs in `runs/`, `reports/`, `data/`; reference data in `catalogs/`.
- **Project B - Day Trader skills package**: `day_trading/`, `day-trader-tests/`, and `.claude/skills/`. It is separate from the crypto bot; see [`day_trading/README.md`](day_trading/README.md). It has its own `day_trading/LICENSE`; no license file exists at the repository root.

```text
.
|-- main.py                         Paper/live CLI and bot orchestration
|-- run_backtest.py                 Fixed older strategy comparison script (no CLI args)
|-- app_dashboard.py                Streamlit dashboard (Binance US REST + optional GRU)
|-- AGENTS.md                       Agent orientation / zero-memory walk-test notes
|-- config/
|   |-- settings.py                 Dataclass configuration defaults
|   `-- measured_costs.json         Cost assumptions used by evolution/evaluation
|-- core/
|   |-- exchange.py                 CCXT live connector + PaperExchange simulator
|   |-- strategies.py               Strategy implementations and get_strategy()
|   |-- strategy_engine.py          Strategy registry, timeframe rules, cost/reward gates
|   |-- indicators.py               Technical indicators
|   |-- risk_manager.py             Risk limits, stops, trailing/breakeven/targets
|   |-- fills.py                    Shared stop/target fill helpers
|   |-- backtester.py               Bar-based backtester and DataDownloader
|   |-- walk_forward.py             Walk-forward evaluation helpers
|   |-- state.py                    SQLite position/state persistence
|   |-- adaptive_leverage.py        Paper-only leverage planner
|   |-- gru_predictor.py            Optional TensorFlow GRU predictor
|   |-- ml_optimizer.py             ML optimization utilities
|   `-- websocket_feed.py           Standalone Binance WebSocket feed prototype
|-- evolve/
|   |-- __main__.py                 `python -m evolve` cycle/holdout/promote CLI
|   |-- propose.py                  LLM candidate proposer (OpenAI-compatible HTTP)
|   |-- evaluate.py                 Candidate validation, cost loading, sandboxed eval
|   |-- gates.py                    FROZEN validation verdict (do not modify)
|   |-- splits.py                   FROZEN calendar-month data splits (do not modify)
|   |-- costs.py                    Learns observed costs from journal CSV
|   |-- report.py, ledger.py        Report writer and append-only ledger reader
|   `-- ledger.jsonl                Append-only audit ledger (never rewrite)
|-- strategies/candidates/          Candidate strategy files
|-- scripts/
|   |-- download_data.py            CCXT candle downloader (resumable)
|   |-- generate_baseline_report.py Walk-forward/baseline report generator
|   |-- parity_replay.py            main.py paper path vs backtester replay
|   |-- paper_report.py             Read-only paper-session report
|   |-- journal_report.py           Trade journal summary report
|   `-- research_trend_sr_prob.py   Read-only research script (see Known gaps)
|-- degen/                          Observation-only collector/store/report package
|-- tests/                          Crypto-bot pytest suite (46 test files)
|-- catalogs/
|   |-- data_kucoin/                9 reference 5m KuCoin CSV samples
|   |-- data_smoke/                 BTC/ETH smoke CSV samples
|   `-- models/                     GRU model and scaler assets
|-- runs/
|   |-- logs/                       Generated bot/audit/decision logs
|   `-- paper/sessions/             Paper session state JSON and SQLite DBs
|-- data/                           Default downloads/state DBs (gitignored)
|-- reports/                        Historical baseline/evolution/parity reports
|-- reports_smoke/                  Smoke baseline report
|-- shelves/parked/gen_08_v3/       Parked gen_08_v3 candidate + PARKED.md
|-- archive/scratch/                Superseded root scratch files + migration note
|-- scratchpad/replace.py           Small dev utility
|-- day_trading/                    Bundled day-trading skills package (Project B)
|-- day-trader-tests/               Tests/fixtures for the skills package
|-- .claude/skills/                 Local copy of the 11 day-trading skills
|-- requirements.txt
`-- .env.example                    Credential/Telegram variable template
```

Local caches, virtual environments, `.env`, `evolve/.llm_env`, `.pytest_tmp*`, and `.codex-pytest-tmp/` are intentionally excluded from the map or git-tracked source.

## Install

Use Python 3.10 or newer (the code uses `X | None` type hints).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`requirements.txt` installs CCXT, pandas, NumPy, requests, python-dotenv, rich, scikit-learn, joblib, websockets, Streamlit, mplfinance, and TensorFlow (except on Apple Silicon macOS). The GRU predictor degrades to fallback mode if TensorFlow/scikit-learn are unavailable.

Copy `.env.example` to `.env` only if you need private credentials or optional variables. `.env.example` documents:

- `API_KEY`, `API_SECRET`, `API_PASSPHRASE` - exchange credentials (left empty for paper trading)
- `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` - optional placeholders; no Telegram notification code is implemented in the Python modules in this snapshot

Never read, log, or commit `.env` or `evolve/.llm_env`.

## Run the bot

Paper mode is the default and requires no private API credentials for simulated execution. `PaperExchange` still fetches public market data from the configured exchange.

```powershell
python main.py
python main.py paper
python main.py paper --symbols BTC/USDT ETH/USDT --strategy ema_rsi_atr
python main.py paper --timeframes 5m 15m --min-timeframe-confirmations 1
python main.py paper --paper-session-id demo-001 --max-cycles 5
python main.py paper --fresh --paper-session-id demo-002
python main.py paper --show-config
```

`--show-config` prints the resolved configuration as JSON without running the bot. `python main.py --help` shows the complete current option list.

### Live-mode guardrails

Live mode is explicit and requires both:

```powershell
$env:CONFIRM_LIVE = "YES"
python main.py live
```

- The `live` positional argument (or `--mode live`) and environment variable `CONFIRM_LIVE=YES` are both required; otherwise the CLI exits.
- `API_KEY` and `API_SECRET` must be present in configuration; missing credentials cause an exit.
- `--fresh`, `--paper-session-id`, `--parity`, `--adaptive-leverage`, `--strategies`, `--timeframes`, `candidate:` strategies, and the listed paper-only risk/gate flags are rejected in live mode.
- `core/exchange.py` defaults to CCXT `binance` with `options.defaultType = "future"`, and `ExchangeConfig.testnet` defaults to `True` (passed to CCXT as `sandbox=True`). Review the exchange, account permissions, and venue before any live use; live mode can place real orders.

### Main CLI options (grouped)

| Option group | Flags and defaults |
|---|---|
| Mode | positional `paper`/`live` (default `paper`), `--mode {paper,live}`, `--demo` (forces paper), `--parity` (paper-only deterministic settings) |
| Strategy/timeframe | `--strategy NAME`, `--strategies NAME...` or `all` (paper-only multi-strategy), `--timeframe TF`, `--timeframes TF...` or `all` (paper-only multi-timeframe), `--min-timeframe-confirmations 0..13` (default 0) |
| Symbols/data | `--symbols SYM...` (space or comma separated), `--scan-all-coins`, `--exchange NAME` (CCXT exchange id, e.g. `binance`, `kucoinfutures`), `--orderbook-limit {20,100}` (default 20), `--capital AMOUNT` (paper starting capital), `--max-cycles N` |
| Reward/cost gates | `--cost-safety-buffer-pct 0.02`, `--min-expected-net-reward-pct 0.02`, `--min-rr-after-costs 0.0` (paper-only gate; 0 = off), `--min-volume-ratio 0.0` (paper-only gate vs prior 20-bar volume; 0 = off) |
| Paper risk gates | `--daily-trade-limit N`, `--cooldown-seconds N`, `--max-daily-loss-pct PCT`, `--max-drawdown-pct PCT` (all paper-only; percentage-point CLI values, converted to fractions internally) |
| Paper sessions | `--paper-session-id ID` (1-64 `[A-Za-z0-9_-]`), `--fresh` (new session, no state restore; refuses an existing session ID) |
| Portfolio target | `--portfolio-profit-target-pct 70`, `--disable-portfolio-profit-target` |
| Sizing | `--max-position-notional-pct`, `--max-open-positions`, `--scale-size-by-rr`, `--min-position-pct 0.25`, `--max-position-pct 0.40`, `--rr-size-low 2.0`, `--rr-size-high 4.0`, `--max-total-position-pct 0.50` |
| Adaptive leverage | `--adaptive-leverage` (paper-only; requires opt-in), `--min-leverage 1.0`, `--max-leverage 3.0`, `--max-margin-allocation-pct 0.50`, `--max-gross-exposure-pct`, `--min-oos-trades 100`, `--leverage-edge-small 0.02`, `--leverage-edge-moderate 0.05`, `--leverage-edge-strong 0.08`, `--leverage-edge-exceptional 0.12`, `--leverage-reduce-drawdown-pct 0.02`, `--leverage-min-only-drawdown-pct 0.04` |
| Simulation | `--hold-minutes 30`, `--maker-fee 0.0002`, `--taker-fee 0.0005`, `--slippage 0.0003`, `--long-only` |

Notes:

- `--scale-size-by-rr` requires `--min-rr-after-costs > 0` and cannot be combined with `--max-position-notional-pct`; it allows at most two open positions by default.
- Paper sessions with the portfolio profit target (enabled by default) or adaptive leverage are limited to one simultaneous open position; `--max-open-positions` greater than 1 is rejected in those modes.
- `--parity` disables paper trailing/breakeven, partial fills, and rejects, and uses deterministic `--hold-minutes`; `scripts/parity_replay.py` uses the same model.
- Tiny orderbook limits other than 20 or 100 are not supported and are skipped with a warning, matching KuCoin Futures' public order-book depth.

### Run state and persistence

- Logging handlers write to `runs/logs/bot.log` and `runs/logs/audit.log`.
- `--paper-session-id` maps to `runs/paper/sessions/paper_<id>.db` and `runs/paper/sessions/paper_<id>.state.json`. Without a session ID, `core/state.py` uses `data/paper.db` in paper mode and `data/live.db` in live mode.
- Paper session state can be resumed by omitting `--fresh`. Recovery checks fail closed (`entries_blocked`) if persisted state is inconsistent.
- **Path caveat:** `main.py` still hard-codes the decision journal to `logs/decisions.csv` and writes run metadata to `logs/run_meta.json` at the repository root, while `scripts/paper_report.py` / `scripts/journal_report.py` default to `runs/logs/decisions.csv`, and `evolve/propose.py` looks for `logs/journal.csv` or `logs/decisions.csv`. Pass `--decisions logs/decisions.csv` (or the report script's positional path) to bridge this until paths are unified.

## Registered strategies

The registry is `STRATEGIES` in `core/strategy_engine.py`; intended timeframes are explicitly whitelisted per strategy. Minimum bars are completed bars required before the strategy can emit a setup.

| Strategy | Direction | Minimum bars | Supported timeframes | Notes |
|---|---|---|---:|---|
| `ema_rsi_atr` | long/short | 30 | 1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h | Triple EMA + RSI + ATR trend following |
| `momentum_scalper` | long/short | 30 | 1m, 3m, 5m, 15m, 30m | Bollinger Band mean reversion + MACD momentum |
| `grid_scalper` | long/short | 30 | 1m, 3m, 5m, 15m, 30m, 1h | EMA-centered grid-style entries |
| `orderbook_imbalance` | long/short | 20 | 1m, 3m, 5m, 15m | Requires OHLCV plus public order book |
| `kairi_disparity` | long/short | 30 | 1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h | 25-period moving-average disparity mean reversion |
| `crypto_laggard` | long only | 20 | 5m, 15m, 30m, 1h, 2h, 4h | Requires peer OHLCV and BTC/USDT leader candles |
| `combined` | long/short | 30 | 1m, 3m, 5m, 15m, 30m, 1h | Runs its four built-in constituent rules |
| `mtf_trend_pullback` | long/short | 720 | 5m only | 5m pullback entry with completed 30m/1h trend context |

Additional strategy behavior:

- Strategies consume completed candles only; `StrategyEngine` drops the forming bar and caches OHLCV/indicator frames, choosing at most one setup per symbol.
- `estimate_reward_cost` rejects targets on the wrong side of entry and targets whose expected net reward after round-trip fees, slippage, funding, safety buffer, and configured minimum does not fit.
- `--strategy candidate:NAME` loads a paper-only candidate only if `NAME` is registered under `paper_only` in `config/paper_candidates.json`. That file is absent in this snapshot.
- Candidate files present in `strategies/candidates/`: `evolve_0005`, `evolve_0006`, `evolve_0007`, `evolve_0009`, `evolve_0010`, `evolve_0013`, `evolve_0016`, `evolve_0018`, `evolve_0020`, `evolve_0021`, `gen_01`, `gen_02`, `gen_03`, `gen_05`, `gen_06`, `gen_07`, and `gen_08` (`.py` files). `gen_08_v3` is parked in `shelves/parked/gen_08_v3/` and is not on the active candidate path.

## Exchanges, endpoints, and network connections

| Component | Venue/endpoint | Details |
|---|---|---|
| Live connector (`core/exchange.py` `ExchangeConnector`) | CCXT class named by `config.exchange.name`, default `binance`; fallback `ccxt.binance` in connector | `enableRateLimit=True`, `options.defaultType='future'`; passes `apiKey`, `secret`, and `password` when `api_passphrase` is set (for passphrase venues such as KuCoin); sets CCXT `sandbox=True` whenever `ExchangeConfig.testnet` is true (default `True`). Supports OHLCV, order books (only limits 20 or 100), balances, positions, tickers, market orders/limit orders with retries and slippage checks, leverage, and cancel-all. |
| Paper simulator (`core/exchange.py` `PaperExchange`) | Public CCXT exchange pinned to `config.exchange.name` (default `binance`) | No private keys or sandbox. Calls `load_markets()`, `fetch_ohlcv`, `fetch_order_book`, and `fetch_tickers` on the public exchange. Pins candle source; enforces KuCoin Futures' 200-candle request cap with forward pagination; orderbook limits 20/100; orderbook cache 5 seconds. Simulates latency, slippage, partial fills, rejects, and minimum contract-size rules. |
| Symbol discovery | CCXT tickers via active exchange | Filters `/USDT` pairs, excludes stablecoin/fiat-like pairs configured in `settings.py` (plus `PEPE/USDT` in download defaults), ranks by 24h quote volume; falls back to `BTC/USDT`, `ETH/USDT`, `SOL/USDT` when empty/error. Config defaults `min_24h_volume_usd=3,000,000`; `ExchangeConnector.fetch_active_symbols` defaults to `5,000,000`. |
| WebSocket prototype (`core/websocket_feed.py`) | Spot: `wss://stream.binance.com:9443/ws`; futures: `wss://fstream.binance.com/ws` | Standalone prototype only; not wired into `main.py`. The file defines `BinanceWebSocketFeed` twice (lines 182 and 257), and neither definition implements `connect()`/`disconnect()` called by `WebSocketManager.start_all/stop_all` or the example main. Treat it as unfinished. |
| Dashboard (`app_dashboard.py`) | `https://api.binance.us/api/v3/klines?symbol=<SYM>&interval=<TF>&limit=<N>` | Hard-coded Binance US public REST endpoint. Symbols in the UI use no slash (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `AVAXUSDT`, `DOGEUSDT`); intervals `1m,3m,5m,15m,1h,4h,1d`; candle limit 100-500 (default 200). No API keys. Separate from the CCXT default exchange. |
| Data downloader (`scripts/download_data.py`, `core/backtester.py` `DataDownloader`) | CCXT exchange selected by `--exchange` (default `binance`) or hard-coded `binance` in `run_backtest.py` | Public `fetch_ohlcv` calls with retries and rate-limit sleep; no private credentials needed for public candles. |
| LLM proposer (`evolve/propose.py`) | OpenAI-compatible chat completions: `POST <LLM_BASE_URL>/chat/completions` (appends path if missing) | `LLM_API_KEY` is read only from `evolve/.llm_env`; `LLM_BASE_URL` and `LLM_MODEL` come from environment or `evolve/.llm_env`. Uses `urllib.request` with Bearer auth. Research idea files are treated as untrusted data in prompts. |
| `degen/` | None | Observation-only package; `ApprovedSourceStub` raises `NotImplementedError` (no network adapter), `FakeSource` is in-memory for tests. No wallet, signing, or order interfaces. |
| Telegram | None implemented | `.env.example` contains optional `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` variables, but no Python module references them in this snapshot. |

## Backtesting, research, and reporting

### Standalone scripts

```powershell
python scripts/download_data.py --help
python scripts/generate_baseline_report.py --help
python scripts/parity_replay.py --help
python scripts/paper_report.py --help
python scripts/journal_report.py --help
streamlit run app_dashboard.py
```

- **`scripts/download_data.py`** defaults: `--exchange binance`, `--timeframe 5m`, `--months 15`, `--top 12` by volume, `--exclude PEPE/USDT`, `--out data`, `--min-coverage 0.98`. Supports resuming existing CSVs, retries with exponential backoff, and drops the forming candle. Use `--symbols` for explicit pairs.
- **`scripts/generate_baseline_report.py`** defaults: `--data data`, `--out reports`, strategies `grid_scalper ema_rsi_atr momentum_scalper kairi_disparity combined`, `--maker-fee 0.0002`, `--taker-fee 0.0005`, `--slippage 0.0003`, `--penetration 0.0001`, `--funding 0.0`, `--test-months 1`, `--bootstrap 2000`, `--seed 7`, `--jobs <cpu-1>`, `--save-trades` optional. It discovers fully covered months from CSV files and writes a dated Markdown report.
- **`scripts/parity_replay.py`** requires `--csv`, `--symbol`, `--start`, and `--end`; defaults `--strategy mtf_trend_pullback`, `--hold-minutes 240`, `--maker-fee 0.0002`, `--taker-fee 0.0005`, `--slippage 0.0003`, `--scenario market`, `--capital 100`, `--out reports`. It replays `main.py` paper execution against the backtester using `ReplayClock` / `ReplayExchange` and a flat forming-candle sentinel.
- **`scripts/paper_report.py`** reads a paper-session SQLite DB in read-only mode (`?mode=ro`), supports `--session-id` (defaults to `runs/paper/sessions/paper_<id>.db`), `--db`, `--decisions runs/logs/decisions.csv`, `--since`, `--until`, `--near-miss-limit 30`, and `--out` (refuses to overwrite).
- **`scripts/journal_report.py`** takes an optional CSV path defaulting to `runs/logs/decisions.csv`.
- **`run_backtest.py`** has no argument parser and runs a fixed comparison: symbols `BTC/USDT`, `ETH/USDT`, `SOL/USDT`; strategies `grid_scalper`, `ema_rsi_atr`, `momentum_scalper`, `combined`; `5m` data from `2026-09-29` to `2026-10-29` downloaded from Binance; `REAL_FEES` vs `ZERO_FEES` scenarios.
- **`scripts/research_trend_sr_prob.py`** is a read-only search-partition research backtest with defaults including `--data data_kucoin` and optional output file; it imports `core.trend_sr_prob`, which is **missing from this checkout**, so it currently fails on import. `tests/test_trend_sr_prob.py` imports the same missing module.

### Results snapshot

`reports/` contains historical reports such as:

- `baseline_kucoin_real.md` (and dated baseline reports): 9 symbols, 5-minute KuCoin data from 2025-08-12 to 2026-11-12 (131,637 bars per symbol for most), cost assumptions documented in the file. `mtf_trend_pullback` showed negative net expectancy in that snapshot; this is not evidence about other periods or settings.
- `evolve_2026-12-04.md`: latest evolution cycle report; `evolve_0021` failed the validation gates (validation trades below 300, confidence interval not above zero, search expectancy not positive, etc.).
- Dated parity reports (`parity_*.md` and mismatch CSVs) for BTC/USDT and ZEC/USDT.
- `reports_smoke/baseline_smoke.md`: small smoke-workflow report snapshot.

`catalogs/data_kucoin/` holds 9 CSV reference files (`BNB`, `BTC`, `ETH`, `NEAR`, `SOL`, `TRX`, `UNI`, `XRP`, `ZEC` all `_USDT_5m.csv`); `catalogs/data_smoke/` holds BTC and ETH 5-minute samples; `catalogs/models/` holds `crypto_gru_model.h5` and `crypto_gru_model_scaler.pkl`. `data/` is the runtime download/DB directory and is gitignored.

## Strategy evolution workflow

The evolution flow is paper-only research. It proposes a small number of candidates, evaluates them on separate search/validation partitions with modeled costs and constraints, records outcomes in the append-only ledger, and allows one holdout run for a validated candidate. Promotion only registers a candidate in `config/paper_candidates.json` for **paper mode**; it is not a live-trading recommendation.

```powershell
python -m evolve --help
python -m evolve cycle --help
python -m evolve holdout --help
python -m evolve promote --help
```

Subcommands:

- **`cycle`**: options `--max-candidates` (1-3, default 3), `--token-budget` (default 12000), `--data data`, `--maker-fee`, `--taker-fee`, `--slippage`, `--long-only`, `--stop-pct 0.02`, `--min-target-pct 0.05`, `--max-leverage 1.0`, `--eval-timeout 1800`, `--hold-minutes 30`, `--idea-file PATH`.
- **`holdout NAME`**: options `--data data`, `--maker-fee`, `--taker-fee`, `--slippage`, `--long-only`; only one holdout attempt is recorded per candidate.
- **`promote NAME`**: requires a `passed` verdict, matching fill-model version, a recorded holdout attempt and result; writes `config/paper_candidates.json` with `{"paper_only": [...]}`.

Frozen guardrails (never modify):

- `evolve/gates.py` - validation verdict rules.
- `evolve/splits.py` - calendar-month partitions: search = first 10 fully covered calendar months, validation = months 11-12, holdout = final 2 months; symbols need at least 14 fully covered months.
- `evolve/ledger.jsonl` - append-only audit ledger; never rewrite or trim.

`evolve/evaluate.py` validates candidate source before loading; allowed imports are only `numpy`, `pandas`, and `core.indicators`; look-ahead/IO and unsafe calls are blocked; candidate evaluation runs in a network-disabled child process with a hard timeout. `evolve/costs.py` reads `runs/logs/journal.csv` by default and writes `config/measured_costs.json`; the current assumptions are maker 0.0002, taker 0.0005, slippage 0.0003, with no per-symbol overrides.

LLM configuration (`evolve/propose.py`): `LLM_API_KEY` is read only from `evolve/.llm_env` (gitignored); `LLM_BASE_URL` and `LLM_MODEL` come from the process environment or that file. Keep credentials out of chat, logs, and commits. The proposer reads search-partition journal context only and does not expose holdout material.

## Dashboard and degen

- **Dashboard:** `streamlit run app_dashboard.py`. It fetches Binance US public klines, computes indicators (`Indicators.calculate_all`), shows price, 25-SMA disparity, RSI, ATR, and a simple chart, and optionally runs `GRUPredictor` (default paths under `catalogs/models/`). If TensorFlow/model files are unavailable, it shows a warning. The dashboard has no trading controls.
- **Degen collector:** observation-only package with no CLI entry point. `Collector` takes an `EventSource` and `DegenStore`, records launch and trade events, and snapshots at 60s, 5m, 15m, 1h, 6h, and 24h horizons. `DegenStore` defaults to `data/degen.db`, uses SQLite with single-writer enforcement, and provides no delete API; `degen/report.py` renders descriptive reports and warns when cohorts have under 100 tokens. Use tests/examples under `tests/test_degen.py` for invocation patterns. There is no production network source and no order or wallet code.

## Tests

The crypto bot has 46 test files under `tests/` covering exchange behavior, candle request caps, contract-size minimums, strategy engine/timeframe logic, risk, exits and fills, restart recovery/reconciliation, paper/backtest parity, reporting, evolution, degen, live guardrails, and environment isolation. `tests/conftest.py` sets `PYTHON_DOTENV_DISABLED=1` and removes exchange credential/environment variables so tests do not inherit local secrets.

```powershell
python -m pytest tests
python -m pytest day_trading/tests
python -m pytest day-trader-tests
```

Note: `tests/test_trend_sr_prob.py` currently fails collection because `core/trend_sr_prob.py` is not present in this checkout.

## Known gaps and caveats in this snapshot

- **Legacy log paths:** as noted above, main writes decisions/run metadata under root `logs/`, while report/evolution defaults use `runs/logs/`. Files under `logs/` are gitignored.
- **WebSocket feed is unfinished:** duplicate class definitions and missing `connect()`/`disconnect()` in `core/websocket_feed.py`; it is not integrated into the trading loop.
- **Trend/S-R research module missing:** `scripts/research_trend_sr_prob.py` and `tests/test_trend_sr_prob.py` reference `core.trend_sr_prob`, absent here. Their default data path `data_kucoin` also predates the `catalogs/data_kucoin` layout.
- **No promoted candidate:** `config/paper_candidates.json` is absent; `candidate:` strategies cannot be selected until a future candidate passes the frozen gates and holdout.
- **Historical reports:** all files in `reports/` and `reports_smoke/` are dated snapshots from specific commits/datasets/fees; do not read them as current profitability evidence.
- **GitHub/branch state:** local working tree includes untracked reference/runtime/restructure content (for example `AGENTS.md`, `catalogs/`, `runs/`, `shelves/`, `archive/`, and some candidates) that may not exist on every remote branch. Check `git status` and the target branch before relying on a path in automation.

## Security and responsible use

- Never commit `.env`, `evolve/.llm_env`, exchange credentials, LLM API keys, Telegram tokens, account identifiers, or private logs. Use least-privilege exchange keys and disable withdrawals.
- Keep paper mode as the default while changing strategies, costs, or risk settings.
- Include realistic fees, slippage, funding where relevant, exchange minimum-order constraints, and out-of-sample partitions in evaluations. Do not infer profitability, safety, or production readiness from sample data, historical reports, tests, or strategy names.
- Treat live trading and leverage as high risk; check exchange rules and local requirements yourself. `testnet=True` (CCXT sandbox) is the configuration default, not a substitute for independently verifying live behavior.

## License

No `LICENSE` file exists at the repository root, so the root crypto project has no declared open-source license in this snapshot. `day_trading/LICENSE` applies to the bundled day-trading package only and does not automatically license the rest of the repository.
