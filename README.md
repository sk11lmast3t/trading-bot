# Unified Crypto Scalper

A Python project for cryptocurrency strategy experiments, historical replay, and paper trading. This guide describes what the checked-in code does today. Strategy examples use invented round-number prices; they are not trade recommendations or claimed results.

> [!IMPORTANT]
> Paper fills and backtests are simulations. They do not prove profitability, guarantee exchange execution, or certify live trading. The MTF score of 0.70 is a fixed ranking score, not a 70% win probability. Keep exchange, market type, leverage and capital explicit in every run.

## Color guide to the architecture

~~~mermaid
flowchart TD
    U["🧑 User selects mode, strategy, symbols, limits"] --> C["⚙️ main.py + config/settings.py"]
    C --> X["🌐 Exchange adapter: candles / optional public order book"]
    X --> B["🕯️ Completed bars, freshness and timeframe checks"]
    B --> S["🧭 StrategyEngine chooses one setup per symbol"]
    S --> H{"LONG / SHORT setup?"}
    H -- "HOLD" --> D["🔎 Funnel records why a gate rejected it"]
    H -- "Candidate" --> Q["📐 Quote, cost, stop and target checks"]
    Q --> R["🛡️ Sizing, margin, stop risk, heat, exposure and halt gates"]
    R --> P["🧪 Paper order and position manager"]
    P --> E["🚪 Stops, targets, trailing / breakeven, time and portfolio exits"]
    E --> DB["🗄️ SQLite state, trade journal and session telemetry"]
    DB --> W["📝 Optional isolated trade-review worker"]
    W --> L["🧠 Loopback Ollama; observational notes only"]

    DB -. "supervised session ends" .-> EV["🧬 Evolve research cycle"]
    EV --> SEARCH["🔬 SEARCH candidate evaluation"]
    SEARCH --> VAL["🧪 Frozen VALIDATION + higher-cost stress"]
    VAL -. "only passing candidate may request one holdout" .-> HO["🔒 One-time HOLDOUT gate"]
    HO -. "human-reviewed promotion command" .-> PROM["📦 Paper candidate registry"]

    HIST["📚 Frozen OHLCV partitions"] --> REPLAY["⏪ Offline replay / backtest"]
    REPLAY --> DS["🧾 Dual-engine outcome rows"]
    DS --> CAL["📊 Offline probability research API"]
    CAL -. "not wired to runtime sizing" .-> S

    classDef user fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E,stroke-width:2px;
    classDef runtime fill:#DCFCE7,stroke:#16A34A,color:#14532D,stroke-width:2px;
    classDef guard fill:#FEF3C7,stroke:#D97706,color:#78350F,stroke-width:2px;
    classDef store fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95,stroke-width:2px;
    classDef research fill:#FCE7F3,stroke:#DB2777,color:#831843,stroke-width:2px;
    classDef model fill:#E0E7FF,stroke:#4F46E5,color:#312E81,stroke-width:2px;

    class U,C user;
    class X,B,S,P,E runtime;
    class H,Q,R guard;
    class DB store;
    class EV,SEARCH,VAL,HO,PROM,HIST,REPLAY,DS research;
    class W,L,CAL model;
~~~

Dotted research arrows mean “may create a reviewable research artifact.” They do not mean automatic strategy replacement. Evolve and the outcome dataset builder are separate from the normal entry path.

## A-to-Z: one paper decision

1. **Choose settings.** The CLI resolves paper/live mode, exchange, symbols, strategy, candle interval, capital and risk caps. The normal default is paper mode; the configured default strategy is ema_rsi_atr.
2. **Get market data.** core/exchange.py fetches OHLCV. Strategies that need it may also read a public order book. Private credentials are not ordinarily needed for public market data.
3. **Keep completed candles.** The strategy engine checks candle freshness, timeframe compatibility and minimum history. MTF rules build higher intervals only from completed lower-interval candles.
4. **Ask the strategy.** A rule returns LONG, SHORT or HOLD, plus planned entry, stop and target when it has a candidate. A score attached to a rule is not automatically a probability.
5. **Check execution plausibility.** Runtime gates check direction and price geometry, round-trip cost versus reward, order-book reference where required, exchange minimums, and available market data.
6. **Size and apply portfolio limits.** Risk code checks quantity/notional, stop risk, leverage and margin limits, existing positions, portfolio heat, daily loss and drawdown halts. A signal cannot override these gates.
7. **Simulate or execute.** In paper mode the exchange adapter simulates the entry and later exits. Live mode exists separately and is not certified by this README.
8. **Manage and record the position.** Stops, targets, trailing/breakeven rules, fees, slippage, funding assumptions, PnL and equity flow into state and reporting.
9. **Explain skips.** HOLD and later-stage rejections are recorded in decision/funnel output. A stage marked not_evaluated means an earlier gate stopped the setup before that stage.

### Worked example: why a setup can still be skipped

Suppose a strategy proposes a LONG at $100, stop $98, target $104. Gross reward is $4 and planned price risk is $2, so raw reward/risk is 2:1. The bot still checks estimated round-trip fees/slippage, position size, stop-risk budget, notional cap, margin, current portfolio exposure and data freshness. If any required check fails, the correct result is skip, even though the chart rule produced a LONG candidate.

## Strategies: one by one

The registry lives in core/strategy_engine.py; rule implementations are mainly in core/strategies.py, core/trend_sr_live.py and core/liquidity_engines.py. A timeframe compatibility check can reject an otherwise valid strategy/timeframe combination.

| Strategy | What it looks for | Illustrative example and limits |
|---|---|---|
| **ema_rsi_atr** | Trend continuation when fast EMA > medium EMA > slow EMA (LONG), or the reverse (SHORT), RSI is in its broad 35–65 band, and configured volume passes. ATR sets stop/target distances. | EMA(8)=103, EMA(21)=101, EMA(55)=99, RSI=52 and passing volume can propose LONG. Stop uses 0.8 × configured ATR multiplier; target uses 2.5 × that multiplier. Confidence is a rule score, not measured win odds. |
| **momentum_scalper** | Mean reversion near lower Bollinger Band with RSI <35 and MACD histogram turning up for LONG; mirror near upper band, RSI >65 and histogram turning down for SHORT. | Price near lower band + RSI 29 + improving histogram may propose LONG toward the middle band. A fast reversal can still hit its 1.5 ATR stop. |
| **grid_scalper** | Fades price stretched 0.3–2.0 ATR away from medium EMA. Below EMA with RSI <60 can propose LONG; above EMA with RSI >40 can propose SHORT. This is a single rule entry, not an automatically expanding DCA grid. | Price 1 ATR below EMA(21), RSI=48: possible LONG, stop follows the ATR/price cap and target is just beyond EMA. A trend can keep moving away from the average. |
| **orderbook_imbalance** | Uses configured-depth public bids versus asks, plus fast/medium EMA direction. Sufficiently positive imbalance with bullish EMA may propose LONG; sufficiently negative imbalance with bearish EMA may propose SHORT. | Illustrative depth imbalance +0.70 exceeds the default +0.60 threshold and agrees with bullish EMAs. A displayed book is a snapshot and does not promise a fill. |
| **kairi_disparity** | Looks for unusually negative 25-period price disparity plus volume or oversold evidence for a panic LONG. Extreme positive disparity with high RSI can propose SHORT. Stops are rigid; it does not average down. | Near the default −5% panic threshold, a below-average price and exhaustion confirmation may propose LONG. Default TP/SL parameters create the bracket; a falling market can keep falling. |
| **crypto_laggard** | Compares a peer return with the configured BTC leader over a short lookback. LONG-only: leader must surge and peer remain nearly flat. | If BTC rises 1.8% over the configured five-bar lookback while a peer moves only 0.1%, it may propose peer LONG, with 1.5 ATR stop and 3 ATR target. Both peer and leader OHLCV are required. |
| **combined** | Runs EMA/RSI/ATR, momentum, grid and Kairi rules. It prefers two or more agreeing signals; a high-confidence Kairi panic LONG can override; it may accept one sufficiently high-scoring signal. | Two bullish rules can form consensus. Conflicting directions or weak single signals produce HOLD. This is a rule ensemble, not a trained ensemble model. |
| **mtf_trend_pullback** | Completed 1h and 30m trend context, followed by a 5m pullback/reclaim. Trend/slope and 30m alignment must agree; 5m RSI pullback and fast-EMA reclaim trigger entry. | In a rising 1h/30m trend, a 5m RSI pullback to 40 or below followed by a fast-EMA reclaim can propose LONG. Stop is 1.5 × 1h ATR; target 3 × that ATR (2R). |
| **mtf_30m_trend_15m_setup_5m_entry** | Completed 30m trend filter → completed 15m pullback/recovery → completed 5m EMA reclaim. LONG and SHORT are mirrored. | 30m trend is up; a completed 15m bar pulls into/reclaims EMA(20); a completed 5m bar crosses its fast EMA. Stop is 1.5 × 15m ATR; target 2R. Its 0.70 is fixed ranking, not 70% probability and cannot choose 15–20× leverage. |
| **trend_sr_prob** | Paper-only support/resistance and trend rule. Uses completed daily, 4h and 1h context, causal swing-zone construction, then 5m price-event and volume confirmation. A fitted model estimates a named target-first event; probability and expected-value gates can return HOLD. | If target-first p=0.68, the code compares it with the context threshold and calculates EV = p × net_target_R + (1−p) × conditional_non_target_R. Calibration is labelled not independently OOS validated. It needs a compatible model artifact and sufficient history. |
| **liquidity_sweep_reversal** | Paper-only research rule: 4h directional regime, confirmed 1h zone, 15m sweep/reclaim and structure shift, then 5m reversal confirmation. Targets an opposing estimated zone and requires at least 1.5 gross R:R. | Price sweeps below confirmed support, closes back above, then 5m confirms upward reversal in an up regime: possible LONG. A wick alone is insufficient. |
| **breakout_retest_continuation** | Paper-only research rule: 4h regime, confirmed 1h zone, accepted 15m breakout with body/volume filters, successful retest, then 5m continuation. Targets an opposing estimated zone; at least 1.5 gross R:R. | Stronger-volume 15m close above resistance, contained retest and 5m reclaim: possible LONG. Failed retest returns HOLD. |

**Whale tracking is not active.** Whale, wallet and CoinLobster connections were removed from the trading path. The liquidity rules infer zones from OHLCV; they do not observe large exchange trades or blockchain wallets.

### Probability, size and leverage are different

- **Rule score:** ranks a setup. It is not a measured chance of winning.
- **Model probability:** estimates a named outcome only when a fitted model is present. It needs chronological independent validation before being treated as calibrated.
- **Position size:** derives from stop distance and configured risk/margin/exposure limits.
- **Leverage:** changes notional/margin relation; it does not make a weak signal accurate or turn 0.70 into 70%.

Normal risk sizing is the default. adaptive leverage and trend_sr_sizing are opt-in paper paths with hard caps. The 15–20× trend_sr_prob profile is unavailable to the MTF 30m/15m/5m rule and is not an exchange guarantee.

## Paper execution, risk and records

### Entry gates

Before paper order submission, the bot may reject for stale/missing candles, strategy HOLD, bad stop/target geometry, reward too small after estimated costs, unavailable reference quote, exchange minimum, zero size, stop-risk budget, position limit, margin/gross-exposure cap, portfolio heat, cooldown, daily loss, drawdown or circuit-breaker state.

### Position lifecycle

The runtime polls symbols, manages exits for open positions, evaluates entries only when trading is not halted, periodically prints telemetry, and persists state. Protective stops and targets use configured paper fill behavior. If one OHLC bar crosses both stop and target, replay uses the adverse-first convention because OHLC does not establish which happened first. Fees, funding and slippage are assumptions unless backed by observed fills.

Paper PnL/equity reports include realized and unrealized results, exposure, margin, heat, drawdown and halt state. A missing/stale mark can block affected risk sizing. Paper does not reproduce queue position, full depth, latency, market impact, every partial fill, venue-specific liquidation or exact funding settlement.

### Signal funnel and zero-trade diagnosis

Decision rows record strategy, symbol, direction when present, setup and stages reached. Read the first failed gate as the main reason a candidate did not proceed. A HOLD is not an order rejection if no candidate was generated.

~~~bash
python -B scripts/signal_funnel_report.py --decisions logs/decisions.csv
~~~

Read-only trade/review reports are available through scripts/paper_report.py, scripts/journal_report.py and scripts/trade_review_report.py.

## Evolve: how research changes are proposed

Evolve in evolve/ is an offline candidate research workflow, separate from the per-cycle trading strategy path.

1. **Cycle settings.** python -B -m evolve cycle records assumptions including fees, slippage, stop, target, hold time, leverage cap and research data.
2. **Candidate proposal.** An optional LLM using a configured compatible endpoint or local Ollama can propose constrained candidate source. Model text is untrusted hypothesis, not evidence.
3. **Source validation.** Evaluator checks the allowed candidate interface/source and runs a research worker. Its subprocess/network restrictions are not an OS security sandbox.
4. **SEARCH replay.** Candidate is tested on the search partition; settings and output are appended to the JSONL ledger.
5. **Frozen VALIDATION.** Current gates require 300+ validation trades, trial-adjusted confidence interval lower bound >0, positive results in a majority of validation months and symbols, positive validation expectancy at 1.5× costs, and positive SEARCH expectancy.
6. **One HOLDOUT attempt.** Only a validation-passing, identity-bound candidate may request one holdout run; repeat attempts are refused.
7. **Explicit promotion.** Passing holdout and unchanged bound source/data/evaluation identity are required before the promote command can register a paper-only candidate. A cycle never auto-promotes and cannot change a strategy already running.

Hypothetical: candidate A has positive SEARCH expectancy but 240 validation trades. It fails the 300-trade gate. HOLDOUT cannot rescue it. This is an example, not a measured result.

~~~bash
python -B -m evolve --help
python -B -m evolve cycle --help
~~~

### Trade-review LLM and supervised session

Trade closes can create an immutable, content-hashed SQLite review snapshot and idempotent local review job. Optional Qwen/Ollama worker reads an allowlisted snapshot and connects to loopback; it has no exchange/order tools. Its wording is a possible-factor hypothesis, not proof of why a trade won/lost, not a calibrated label, and not code modification.

scripts/paper_session_supervisor.py can run a fresh bounded paper session, prepare a session-specific trend_sr_prob model from SEARCH, start the local review worker, drain queued jobs, and request one offline Evolve cycle after the bot exits. It is optional. A Qwen model name containing “hermes” does not establish external Hermes runtime/MCP integration.

## Dual-engine outcome research

This new research path is downstream from trading:

- core/liquidity_engines.py adds causal pre-entry feature snapshots to the two exploratory engines; it does not add probability gates.
- core/dual_outcomes.py simulates linear LONG/SHORT outcome accounting, fees, slippage, funding, stop-gap fills, target fills and time exits. When one candle touches stop and target, stop wins the ambiguity.
- scripts/build_dual_engine_outcomes.py creates one non-overlapping stream per symbol/engine from exactly one frozen SEARCH or VALIDATION partition. It records engine, side, feature/entry/outcome times, itemized costs and source hash. No HOLDOUT mode; refuses overwrite.
- core/dual_probability.py is an offline engine-and-direction model API with chronological fit/calibration and frozen validation handling. It is not connected to runtime size or leverage.

**Evidence/limit:** math and synthetic builder tests pass. A bounded one-week BTC VALIDATION smoke replay produced zero rows. Full SEARCH/VALIDATION datasets have not been generated and audited; no probability performance claim is made.

~~~bash
python -B scripts/build_dual_engine_outcomes.py \
  --data data_kucoin --partition validation --symbols BTC/USDT \
  --start "2026-07-01 00:00:00" --end "2026-07-08 00:00:00" \
  --out /tmp/btc-validation-week.jsonl
~~~

Check the frozen dataset and output location before running. An empty smoke window does not prove the entire partition has no signals.

## Project map

~~~text
.
├── main.py                         CLI and runtime loop
├── config/                         settings, risk/execution defaults, costs
├── core/
│   ├── exchange.py                 market-data adapter, paper/live boundary
│   ├── strategies.py               classic, combined and MTF rules
│   ├── strategy_engine.py          registry, interval compatibility, arbitration
│   ├── liquidity_engines.py        two paper-only exploratory rules/features
│   ├── trend_sr_prob.py            causal S/R and probability math
│   ├── trend_sr_live.py            paper wrapper and model checks
│   ├── dual_outcomes.py            offline outcome accounting
│   ├── dual_probability.py         offline probability API
│   ├── risk_manager.py             sizing and portfolio risk gates
│   ├── fills.py                    shared stop/target fill math
│   ├── state.py                    SQLite state, journal and review outbox
│   └── trade_review_worker.py      optional local LLM observations
├── evolve/                         proposal, replay, gates, ledger, promotion
├── scripts/                        training, reports, replay, session tools
├── strategies/candidates/          reviewed paper candidate source
├── models/                         model artifacts; inspect provenance
├── data/, data_kucoin/, data_smoke/ local/research OHLCV datasets
├── reports/, reports_smoke/        research/report outputs
├── tests/                          crypto project tests
├── day_trading/                    separate day-trading project tree
└── day-trader-tests/               separate test tree
~~~

The day_trading tree is not the crypto runtime. Whale/CoinLobster adapters are not active in the crypto trading path.

## Setup and safe commands

Windows PowerShell:

~~~powershell
py -3.10 -m venv .venv
. .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -B main.py --help
~~~

Linux:

~~~bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B main.py --help
~~~

Preview resolved configuration without starting the bot:

~~~bash
python -B main.py paper --exchange kucoinfutures \
  --strategy mtf_30m_trend_15m_setup_5m_entry --timeframe 5m \
  --symbols BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \
  --capital 100 --max-leverage 1 --show-config
~~~

This is a preview, not a data/trade test. Verify venue market type, symbol syntax, candle history, contract minimums and public data availability. Do not use live mode as a test.

Configured repository test discovery:

~~~bash
python -B -m pytest -q
~~~

Report separate test-tree collection/errors separately; never call a partial run full-repository success.

## Safety boundaries and known limits

- No profitability or calibrated win-rate guarantee.
- Dual-engine history is OHLCV simulation, not exchange-observed outcomes.
- The one-week BTC validation smoke had zero candidate rows; full dataset production and population audits remain.
- Estimated zones are not actual order-book liquidity, whale trades or on-chain transfers.
- Liquidation estimates do not reproduce every venue maintenance tier, mark-price rule, contract rounding, liquidation fee or funding time.
- Paper/backtest cannot prove intrabar order, queue position, fills or market impact.
- Probability-driven leverage is not enabled for MTF 30m/15m/5m.
- Evolve restrictions are not an OS filesystem sandbox; Evolve is optional research, not live self-modifying code.
- Local review notes are hypotheses, not training labels or proven causal explanations.
- Receiver-side feedback deduplication and exactly-once model-call delivery are not guaranteed.
- External Hermes runtime/MCP integration is not present or verified.
- No CoinLobster or whale-tracking data source is active in the trading path.
