# Unified Crypto Scalper

Python research and trading framework for crypto strategies, paper trading, historical evaluation, and controlled live exchange execution. The repository also contains an independent Claude Code day-trading skills package under [`day_trading/`](day_trading/).

> **Risk notice:** Cryptocurrency trading can lose money. Backtests and paper simulations are not guarantees of live results. Start with paper mode, review costs and risk settings, and do not use funds you cannot afford to lose.

## Repository snapshot

Public GitHub figures checked on **December 3, 2026**:

| Item | Snapshot |
|---|---:|
| Stars | 1 |
| Forks | 1 |
| Default branch | `main` |
| Commits on the locally synced `main` branch | 176 |
| Latest push shown by GitHub | December 1, 2026 |
| Published GitHub releases | 0 |

Stars and forks change over time. The commit total is the count of commits reachable from the `main` branch in the checkout used for this README update; check the [repository](https://github.com/sk11lmast3t/trading-bot) for a newer snapshot.

The latest visible `main` changes include opt-in risk/reward position sizing for paper runs, throttled warnings for stale or broken candle feeds, KuCoin Futures candle pagination, and a read-only paper-run report.

## What the crypto project contains

- **Strategies:** EMA/RSI/ATR trend following, Bollinger/MACD momentum, grid, order-book imbalance, Kairi disparity mean reversion, crypto laggard rotation, multi-timeframe trend pullback, and a consensus strategy.
- **Market data and exchanges:** CCXT exchange integration, candle downloads, active-symbol discovery, WebSocket market feeds, and persisted market data used for evaluation.
- **Evaluation:** Cost-aware backtesting, walk-forward evaluation, paper/backtest parity replay, candidate evaluation, and evolution reports.
- **Trading costs:** Maker/taker fees, slippage, configurable funding assumptions, fill modeling, and minimum net reward checks.
- **Risk controls:** Daily loss and drawdown gates, position and exposure limits, cooldowns, stop and trailing-stop handling, recovery checks, and optional paper-only risk/reward sizing and adaptive leverage.
- **Review tools:** Paper-run reports, trade journal reports, baseline reports, and parity comparisons.
- **Optional models:** GRU prediction model files and a machine-learning optimizer. The GRU filter is disabled by default in configuration.
- **Dashboard:** Streamlit app at `app_dashboard.py`.

The default symbol examples in configuration are BTC/USDT, ETH/USDT, and SOL/USDT. Actual markets depend on the selected exchange and its available symbols.

## Install

Use Python 3.10 or newer, then install the dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` if you need exchange credentials or optional Telegram notifications. Keep real credentials in `.env`; never commit or paste their values into issues, logs, screenshots, or documentation. Paper mode does not require exchange API credentials for private account access, though it may fetch public market data from the selected exchange.

## Run the crypto bot

Paper mode is the default:

```bash
python main.py
```

Equivalent explicit paper command:

```bash
python main.py paper
```

Run a bounded paper session with a stable session ID and a few cycles:

```bash
python main.py paper --paper-session-id demo-001 --max-cycles 5
```

Select symbols, a strategy, or timeframes:

```bash
python main.py paper --symbols BTC/USDT ETH/USDT --strategy ema_rsi_atr
python main.py paper --timeframes 5m 15m --min-timeframe-confirmations 1
```

Run the configured live mode only after reviewing exchange configuration, account permissions, order sizing, and risk settings:

```bash
python main.py live
```

Live mode can place real exchange orders. The repository's presence of live-mode code does not establish that a particular exchange/account setup is safe or profitable. Verify all settings and exchange behavior independently before enabling it.

### Common paper options

The CLI exposes additional options; run `python main.py --help` for the complete up-to-date list.

| Option | Purpose |
|---|---|
| `--strategy NAME` | Choose one registered strategy. |
| `--strategies NAME...` | Run selected strategies or `all` where supported. |
| `--symbols SYMBOL...` | Restrict the run to explicit exchange symbols. |
| `--timeframe TF` / `--timeframes TF...` | Select candle intervals. |
| `--min-timeframe-confirmations N` | Require higher-timeframe confirmations. |
| `--min-rr-after-costs VALUE` | Paper-only minimum reward/risk after modeled costs; `0` disables it. |
| `--min-volume-ratio VALUE` | Paper-only last-closed-candle volume threshold against the prior 20-bar average; `0` disables it. |
| `--scale-size-by-rr` | Enable opt-in risk/reward-based sizing for paper runs. |
| `--paper-session-id ID` | Create or resume an isolated paper session. |
| `--fresh` | Start paper mode without restoring persisted positions. |
| `--max-cycles N` | Stop after a fixed number of cycles. |
| `--show-config` | Print resolved configuration and exit. |
| `--parity` | Use deterministic settings for paper/backtest parity workflows. |

Some safety gates are paper-only; the CLI rejects their use in live mode. Consult the built-in help before relying on a flag or default.

### Registered strategies

| Strategy name | Summary |
|---|---|
| `ema_rsi_atr` | EMA trend with RSI and ATR filters. |
| `momentum_scalper` | Bollinger-band mean reversion with MACD confirmation. |
| `grid_scalper` | EMA-centered grid-style entries. |
| `orderbook_imbalance` | Order-book depth imbalance signal. |
| `kairi_disparity` | 25-period moving-average disparity mean reversion. |
| `crypto_laggard` | Relative-move laggard rotation using a leader and peers. |
| `mtf_trend_pullback` | Multi-timeframe trend/pullback setup. |
| `combined` | Consensus strategy combining selected component strategies. |
| `candidate:NAME` | Candidate strategy registered for paper mode after evolution workflow checks. |

## Backtesting and research workflow

Download candle data (see `python scripts/download_data.py --help` for options), then generate a baseline report:

```bash
python scripts/download_data.py --help
python scripts/generate_baseline_report.py --help
python run_backtest.py --help
```

Run the paper-only strategy-evolution commands:

```bash
python -m evolve --help
python -m evolve cycle --help
python -m evolve holdout --help
python -m evolve promote --help
```

The evolution flow proposes a limited set of candidates, evaluates them on separate search and validation partitions with modeled costs and constraints, records outcomes in a ledger, and permits one holdout attempt for a validated candidate. Promotion registers a candidate for **paper mode only**; it is not a recommendation or proof of live profitability. If using an LLM-backed proposer, configure its client in your own environment and treat research idea text as untrusted input.

Other research and review entry points:

```bash
python scripts/parity_replay.py --help
python scripts/paper_report.py --help
python scripts/journal_report.py --help
streamlit run app_dashboard.py
```

## Configuration and data

- `config/settings.py` defines exchange, symbol, strategy, risk, execution, backtest, and adaptive-leverage settings.
- `config/measured_costs.json` provides the cost assumptions consumed by the evaluation workflow; review these values for the venue and period you are studying.
- `.env.example` documents credential variable names and optional Telegram variables. It contains placeholders only.
- `data/` is the default runtime/download location. Data availability depends on the local environment and download workflow.
- `data_kucoin/` contains checked-in 5-minute sample CSVs for BNB, BTC, ETH, NEAR, SOL, TRX, UNI, XRP, and ZEC against USDT.
- `data_smoke/` contains small BTC and ETH sample datasets for smoke workflows.
- `models/` contains the GRU model and scaler assets referenced by configuration.
- `logs/`, `reports/`, and runtime databases may be created or updated by commands. Their presence and contents depend on which workflows have been run.

Historical reports in `reports/` and `reports_smoke/` are snapshots from specific datasets, settings, and code versions. They are not current performance claims. Re-run the evaluation with documented data, fees, slippage, and code before drawing conclusions.

## Project map

```text
.
├── main.py                         Main paper/live CLI and run orchestration
├── app_dashboard.py                Streamlit dashboard
├── run_backtest.py                 Backtest entry point
├── config/                         Runtime and measured-cost configuration
├── core/                           Exchange, strategies, fills, risk, state, backtest,
│                                   walk-forward, ML, and WebSocket components
├── evolve/                         Candidate proposal, evaluation, gates, ledger, reports
├── strategies/candidates/          Checked-in example/evolution candidate strategies
├── scripts/                        Data download, report, journal, and parity utilities
├── degen/                          Separate data collector, source, store, and report tools
├── tests/                           Crypto bot unit/integration tests and fixtures
├── data/                            Default runtime data location (may be created locally)
├── data_kucoin/                     Checked-in exchange candle samples
├── data_smoke/                      Small smoke-test candle samples
├── models/                          GRU model and scaler assets
├── reports/                         Historical backtest/evolution/parity reports
├── reports_smoke/                   Small smoke-workflow report snapshots
├── day_trading/                     Distributable Claude Code day-trading plugin package
├── day-trader-tests/                Tests and fixtures for the day-trading skills
├── .claude/skills/                  Repository-local Claude skills, matching day_trading skills
├── scratchpad/                      Small development utility scripts
├── logs/                             Runtime log location (generated)
├── requirements.txt                Python dependencies
└── .env.example                     Safe credential-variable template
```

The map describes tracked project folders plus runtime locations created by commands. Local caches, virtual environments, generated logs, and temporary pytest directories are intentionally not part of the source tree.

### Crypto source files

- `config/`: `__init__.py`, `settings.py`, and `measured_costs.json`.
- `core/`: `__init__.py`, `adaptive_leverage.py`, `backtester.py`, `exchange.py`, `fills.py`, `gru_predictor.py`, `indicators.py`, `ml_optimizer.py`, `risk_manager.py`, `state.py`, `strategies.py`, `strategy_engine.py`, `walk_forward.py`, and `websocket_feed.py`.
- `evolve/`: `__init__.py`, `__main__.py`, `costs.py`, `evaluate.py`, `gates.py`, `ledger.py`, `ledger.jsonl`, `propose.py`, `report.py`, and `splits.py`.
- `scripts/`: `download_data.py`, `generate_baseline_report.py`, `journal_report.py`, `paper_report.py`, and `parity_replay.py`.
- `degen/`: `__init__.py`, `collector.py`, `report.py`, `source.py`, and `store.py`.
- `strategies/candidates/`: checked-in `evolve_0005.py`, `evolve_0007.py`, `evolve_0009.py`, and `evolve_0010.py` candidate examples.
- `tests/`: crypto-bot tests covering the exchange, data, strategy engine, costs, exits, state/recovery, risk, paper behavior, parity, evolution, reporting, and safety paths; `conftest.py` and `__init__.py` support the suite.
- `data_kucoin/`: 5-minute `*_USDT.csv` samples for BNB, BTC, ETH, NEAR, SOL, TRX, UNI, XRP, and ZEC. `data_smoke/` contains BTC and ETH 5-minute samples.
- `reports/`: dated baseline, evolution, and BTC/ZEC parity reports, including mismatch CSVs. `reports_smoke/` contains a smoke baseline report.
- `models/`: `crypto_gru_model.h5` and `crypto_gru_model_scaler.pkl`.
- Root entry/config files: `.gitignore`, `.env.example`, `requirements.txt`, `main.py`, `run_backtest.py`, `app_dashboard.py`, and `README.md`.
- Root development and historical artifacts: `apply_all.py`, `r2.py`, `rewrite.py`, `test_trace.py`, `test_exits_result.txt`, `audit_full_run.txt`, `audit_test_out.txt`, `audit_test_out2.txt`, `backtest_report.superseded.md`, `backtest_results.txt`, `err_test.txt`, `share2.txt`, and `share3.txt`. These are retained files from project work; use the named entry points above for normal operation.

### Day-trading skills package

`day_trading/` is a second project bundled in this repository, separate from the crypto bot. It includes `.claude-plugin/marketplace.json` and `plugin.json`; 11 skill folders (`trader-alerts`, `trader-analyst`, `trader-broker`, `trader-budget`, `trader-entry`, `trader-exit`, `trader-news`, `trader-pelosi`, `trader-risk`, `trader-scanner`, and `trader-timemachine`); and `tests/` with recorded fixtures organized by skill. `.claude/skills/` provides repository-local versions of those 11 skills; `day-trader-tests/` contains a matching top-level test suite and fixture set. See [`day_trading/README.md`](day_trading/README.md) for that package's install and usage instructions.

## Tests

The crypto bot tests are in `tests/`. The bundled skills have test suites in both `day_trading/tests/` and `day-trader-tests/` with fixtures alongside them. Run the relevant suite from the repository root after installing dependencies:

```bash
python -m pytest tests
python -m pytest day_trading/tests
python -m pytest day-trader-tests
```

## Security and responsible use

- Never commit `.env`, exchange credentials, Telegram tokens, account identifiers, or private logs. Use least-privilege exchange keys and disable withdrawals.
- Keep paper mode as the default while checking new strategies and configuration changes.
- Include realistic fees, slippage, funding where relevant, and exchange minimum-order constraints in evaluations.
- Do not infer profitability, safety, or production readiness from sample data, historical reports, test success, or a strategy name.
- Treat live trading and leverage as high risk; check exchange rules and local requirements yourself.

## License

No license file is present at the repository root, so the root crypto project currently has no declared open-source license. The bundled [`day_trading/LICENSE`](day_trading/LICENSE) applies to that package; it does not automatically license the entire repository.
