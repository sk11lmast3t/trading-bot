# System Architecture — Unified Crypto Scalper (Audit Snapshot)

## Current review workspace

The sections below retain earlier audit snapshots unless they are repeated in
the current-status list here. This list describes the current working changes.

- `trend_sr_prob` is paper-only. Completed 1D direction and 4H regime
  constrain 1H zones and 5M entry events. The paper wrapper passes the strict
  completed-candle HTF frames into the strategy decision code; it does not
  independently resample the higher timeframes. A sweep or breakout and its
  volume check are separate. The live decision path does not append synthetic
  future candles or simulate future outcomes.
- Paper execution checks an order-book reference against the planned stop
  and target before sizing. A quote does not guarantee a fill or depth for
  the full order.
- Whale tracking, wallet hunting, radar adapters, and market-flow providers
  have been removed. No strategy or replay command accepts external whale data.
  Historical report files and the saved probability-model schema are preserved;
  the old model's final feature slot is now hard-coded to zero for compatibility.
- Models require fitted, finite coefficients and compatible feature metadata.
  Target-first probability and conditional non-target return are used for EV.
  Calibration and profitability still require fresh out-of-sample evidence.
- Paper and replay liquidation boundaries are estimates. Exchange tiers,
  funding settlement timing, mark prices and liquidation fees require separate
  exchange-specific validation.
- Research snapshots bind data and candidate content. Evolve promotion requires
  a passing bound holdout, revalidates the current coverage-checked history
  fingerprint, and paper execution checks the registered source hash. Baseline
  and parity reports are labeled exploratory; generic frame/cache methods are
  not formal research gates.
  The snapshot process is not an operating-system security boundary. Full
  source histories remain accessible to the local account. The candidate worker
  is network-disabled but is not a restricted OS account or filesystem sandbox.
- Portfolio risk checks use completed 5M marks and block entries when marks
  are unavailable. The paper adaptive sizing planner also rejects missing or
  stale marks on existing positions. Intrabar extrema and simultaneous fills
  remain uncertain.
- Feedback delivery uses a durable local outbox. Ambiguous sends require
  reconciliation and are not automatically retried. Receiver deduplication and
  end-to-end delivery have not been verified.
- Pytest now discovers the crypto tests and both day-trading test trees with
  distinct import names. The duplicate day-trading cases remain separately
  collected and are not excluded.

Audit date: 2026-12-25. Audit worktree: `trading-bot-audit-dev`, branch
`feat/server-audit-safety-hardening`, based on `origin/main` commit `5c9e2f8`.
Reference only: local `unified-crypto-scalper` checkout at `e2e67ab` (dirty,
untouched); configured remote `origin/main` reported `7fcac494d4776116a93b91a7d8a16ffd74801764`
(ahead/different; not fetched, merged, reset, or deployed).

## Current multi-timeframe paper workflow

mtf_30m_trend_15m_setup_5m_entry is a separately selectable paper rule. The engine downloads and closes 5-minute candles; the strategy builds only fully completed 15-minute and 30-minute bars. It requires a 30-minute EMA(20) trend and slope, a direction-matched 15-minute EMA(20) pullback/recovery in the recent four completed bars, and a 5-minute close crossing back through the fast EMA. Stop distance is 1.5 x 15-minute ATR(14); target distance is 2R. The score of 0.70 is a fixed ranking value, not an estimated win probability. Existing cost and portfolio risk checks remain downstream. The older mtf_trend_pullback and trend_sr_prob strategies remain available and unchanged.

This repository does not contain or verify a Hermes runtime, Hermes MCP server, or Hermes attachment to an external review folder. External VPS components were reported by the user but were not inspected from this workspace. Evolve has an optional local Ollama proposal path that is invoked explicitly and remains separate from trading execution; no external Hermes wiring is established here.

The current research probability artifact was trained for the old hourly decision setup. It is deliberately not attached to this new rule. Calibrated probability-dependent targets or leverage require independent chronological training/evaluation for this exact feature and entry definition. Evolve may evaluate candidate source in its documented research path; it does not automatically rewrite or deploy production strategy code. Any externally operated Hermes assistant is outside this repository's verified boundary and must not receive exchange credentials or permission to run orders.

## Separate liquidity research engines

`core/liquidity_engines.py` adds two distinct registry entries, `liquidity_sweep_reversal` and `breakout_retest_continuation`. Both consume 5m OHLCV and build completed 15m, 1h, and 4h context. Confirmed 1h swing pivots are clustered into estimated support/resistance zones; equal-high/low clusters are labeled separately. Prior UTC day/week highs and lows are added only from complete contiguous hourly buckets. A pivot is only used after its right-side confirmation bars are complete. A market-structure summary exposes HH/HL/LH/LL, confirmed swing levels, completed-close breaks, and a descriptive consolidation range. The sweep engine requires a zone sweep/reclaim, a completed 15m structure shift, and a 5m reversal confirmation. The breakout engine requires a volume/body-qualified accepted 15m breakout, retest, and 5m continuation confirmation. Both use the opposing estimated zone as a structural target and reject setups below a 1.5 gross reward/risk ratio. Their 0.50 field is a fixed ranking score, not a probability. They are paper-only, do not set leverage, and use OHLCV-derived information only. No independent performance validation has been run.

The current implementation does not yet persist zone lifecycle across restarts or use exchange-observed liquidity. Offline calibration code exists, but no engine-specific training samples have been qualified. These engines remain exploratory rules and do not replace the default strategy. HOLD reasons are propagated through the strategy engine and decision CSV for diagnosis without changing the entry criteria. The engines are registered for the paper strategy path and reject live-mode configuration; no validated futures execution equivalence is claimed.

`scripts/build_dual_engine_outcomes.py` produces offline engine-specific setup/outcome rows for one frozen SEARCH or VALIDATION partition at a time. It uses each engine's causal analyzer, one non-overlapping trade stream per symbol/engine, and the shared gap-aware stop/strict-through target fills. Rows retain engine, side, regime, feature time, complete itemized costs, target-first/stop-first/time-expiry/net-profit labels, and source hashes. It refuses HOLDOUT and output overwrite. Synthetic math and builder tests pass. A bounded one-week BTC VALIDATION smoke replay produced zero rows; full SEARCH/VALIDATION datasets have not been generated or audited. These are OHLCV simulations, not exchange-observed fills.

`core/dual_probability.py` fits one L2 logistic model and Platt calibrator per engine and direction, requires pre-entry features and post-entry labels, purges overlapping outcomes across chronological SEARCH subwindows, and reports a frozen validation partition separately. Its feature schemas intentionally omit bid/ask spread because the archived OHLCV data has no verified historical spread observations; cost assumptions are explicit inputs instead. The API refuses HOLDOUT rows and LLM hypothesis records. It does not supply runtime setup confidence, size, or leverage. No historical engine-specific dataset has yet been qualified, so no probability calibration or performance result is claimed.

## Post-trade review boundary

On paper trade close, `main.py` records the trade outcome and its immutable review snapshot through `core/state.py` in one SQLite transaction. Stable `trade_id` values prevent duplicate trade/snapshot/job rows. Snapshot rows have database triggers that reject updates and deletes, and a checksum is verified on read. The separate `core.trade_review_worker` claims durable jobs with a bounded attempt count and lease, sends only an allowlisted snapshot to a local loopback Ollama endpoint, validates a narrow JSON response, and stores an idempotent report. It does not receive exchange API headers or expose order tools. A crashed/expired job can be reclaimed; a final ambiguous failure stays visible as `analysis_unknown`. This gives a recoverable local review record, not exactly one model invocation. `scripts/trade_review_report.py` provides read-only daily/weekly UTC summaries of saved jobs, outcomes, and repeated model wording; it does not infer causes, establish profitability, or call a model. No Hermes MCP server or memory aggregation is wired.

`scripts/paper_session_supervisor.py` can start the trade-review worker automatically for one fresh paper session, pointing it at that session's own SQLite database. It verifies that the configured model is installed on loopback Ollama before the bot starts, trains a per-session `trend_sr_prob` artifact from SEARCH only, starts the worker when the session database appears, retries an exited worker, and gives queued jobs a bounded drain interval at shutdown. After the bot exits, it can pass a bounded summary of recorded session outcomes and completed review hypotheses to one Evolve cycle as an untrusted research idea. The training artifact does not read validation or holdout, and its probabilities are not independently validated win frequencies. Session notes are not model labels, calibration evidence, or validation evidence. Evolve may create an append-only ledger entry and candidate source for offline review; it cannot auto-promote a candidate or edit the running strategy. Evolve proposal HTTP calls allow up to five minutes for slower local CPU inference; Search/Validation evaluation timeout remains separate. These components are optional and paper-only. The local Qwen model name containing “hermes” is a model identifier; it does not establish integration with an external Hermes agent or runtime.

## 1. Scope, method, and trust boundaries

- Source of truth for local code: this git worktree. Source of truth for
  production state: **server reports only** (no SSH/runtime access from this
  Windows host). No production state, model, journal, outbox, ledger, report,
  backup, dataset, tmux session, or service was read, modified, restarted, or
  executed.
- Secrets (`.env`, `evolve/.llm_env`, `~/agents-lab/state/webhook.env`, webhook
  auth URLs) were never read, printed, copied, or committed. No real webhook
  requests were sent.
- Out of scope and untouched: separate day-trading project
  (`day_trading/`, `day-trader-tests/`, `.claude/skills/`), server-side `fut3`
  paper run, production `/home/ubuntu/trading-bot` on `main` `5c9e2f8`.
- No backtests, evolution cycles, Hermes runs, deployments, model replacements,
  production leverage changes, or production strategy-config changes were made.

## 2. Repository map at this branch HEAD

| Area | Files / packages | Role |
|---|---|---|
| Entry points | `main.py`, `run_backtest.py`, `app_dashboard.py` | Paper/live bot CLI, fixed backtest script, Streamlit dashboard |
| Config | `config/settings.py`, `config/measured_costs.json` | Dataclass defaults (paper mode), observed cost assumptions |
| Core runtime | `core/exchange.py`, `risk_manager.py`, `fills.py`, `state.py`, `indicators.py`, `strategies.py`, `strategy_engine.py`, `backtester.py`, `candle_cache.py`, `walk_forward.py`, `adaptive_leverage.py`, `signal_funnel.py` | Exchange simulation/connector, risk, fills, SQLite/state persistence, indicators, strategies and deterministic multi-strategy/timeframe arbitration, backtesting, leverage planning, structured per-stage paper decision records |
| Trend/S-R research | `core/trend_sr_prob.py`, `trend_sr_live.py`, `trend_sr_sizing.py`, `trend_sr_early_exit.py` | Isolated probability-model research, paper wrapper, and opt-in sizing/early exit; legacy model dimension remains neutral |
| ML | `core/gru_predictor.py`, `core/ml_optimizer.py`, `models/` | Optional TensorFlow GRU filter (default off) and ML utilities; GRU assets present |
| Evolution | `evolve/__main__.py`, `propose.py`, `evaluate.py`, `gates.py`, `splits.py`, `costs.py`, `report.py`, `ledger.py`, `ledger.jsonl` (append-only) | Candidate proposal, network-disabled subprocess evaluation with source restrictions and identity checks, validation gates, calendar splits, reports; no OS sandbox |
| Candidates | `strategies/candidates/gen_*.py`, `evolve_*.py` | Experimental strategy products; none promoted |
| Scripts | `scripts/*.py` | Data download, baseline/paper/journal/parity reporting, trend-S-R research/training/replay, coverage/hold-funnel and structured signal-funnel reports |
| Other packages | `degen/` (observation collector/store/report), `scratchpad/`, tests in `tests/` | Independent observation-only tooling and tests |
| Data | `data_kucoin/` (9 symbols), `data_smoke/` (2 symbols), `reports/`, `reports_smoke/` | Tracked sample CSVs and historical report snapshots |
| Audit modules | `core/htf_context.py`, `data_coverage.py`, `replay_accounting.py`, `hold_diagnostics.py`, `signal_funnel.py`, `feedback_outbox.py`; `scripts/coverage_report.py`, `hold_funnel_report.py`, `signal_funnel_report.py`, `replay_paper_exits.py` | HTF and runtime signal-stage telemetry plus offline read-only reports |

Note: `catalogs/`, `runs/`, `shelves/`, and `archive/` described in some
workspace notes are not tracked at this HEAD; local `logs/` and
`data/paper_sessions/` are absent here.

## 3. Runtime architecture (paper/live bot)

```
exchange/PaperExchange public candles + account marks
        │
        ▼
main.UnifiedCryptoBot.run()  (5s polling loop, per-cycle exits first)
        │
        ├─ check_exits(symbol) ──► risk_manager / fills / exchange order or paper sim
        │                          └─ persist_state() ─► SQLite / state snapshot (JSON/SQLite session)
        │
        ├─ portfolio profit target check (paper)
        │
        └─ process_symbol(symbol)
              ├─ StrategyEngine.evaluate() or single strategy.analyze()
              │     └─ deterministic strategy/timeframe arbitration, cost/reward filter,
              │        timeframe compatibility/volume checks
              ├─ decision record built (DECISION_FIELDS in main.py)
              │     └─ signal_funnel_json records stage result, IDs, values, and reason
              ├─ HOLD / skip branches write status:
              │     skipped:hold, skipped:cost:..., skipped:risk:...,
              │     skipped:long_only, skipped:gru_filter:..., skipped:position_open,
              │     skipped:max_positions, skipped:trend_sr_sizing:...,
              │     skipped:adaptive_risk:..., skipped:rr_sizing:..., skipped:zero_size,
              │     skipped:max_position_notional, skipped:stop_risk:...,
              │     skipped:portfolio_heat:..., skipped:maker..., skipped:entry...,
              │     skipped:stop_loss_rejected, skipped:error:..., unknown:...
              ├─ risk governor / sizing / stop & target placement
              └─ exchange order submission (paper or live) + decision log append
```

Decision journal (`logs/decisions.csv`) uses the `DECISION_FIELDS` schema in
`main.py`, including identifiers/timing, signal/status,
fill/fee/slippage/exit fields, observation fields (`atr_1h_pct`,
`ema20_1h_slope_sign`, `trend_30m`, `rsi_5m`, ...), cost/reward fields, risk
fields, `strategy_skip_reasons` (JSON dict of `strategy@timeframe -> reason`),
and `signal_funnel_json` (ordered structured gate events). Probability
summaries use only explicit model-output events; HOLD confidence is not treated
as a probability. Downstream gates are recorded as not evaluated when an
upstream stage rejects the opportunity.

### Mode and safety defaults (`config/settings.py`, inspected)

- `mode = "paper"`; default symbols BTC/ETH/SOL, 5m timeframe, active strategy
  `ema_rsi_atr`; live requires explicit mode plus `CONFIRM_LIVE=YES`.
- Paper mode uses `PaperExchange` / risk state; live uses `ExchangeConnector`
  (CCXT, `testnet=True` config default, real orders possible if enabled — not
  exercised).
- GRU filter disabled (`use_gru_filter=False`); assets under `models/`.
- `adaptive_leverage.enabled=False` (paper-only opt-in, min 1×–max 3×).
- `trend_sr_sizing.enabled=False`; the current local opt-in profile requests
  probability-scaled 15×–20× leverage, 7.5%–10% stop-risk budget, and a 40%
  portfolio margin ceiling. Stop-risk and the estimated isolated liquidation
  boundary can reduce size or reject a setup. The score from the separate
  30m/15m/5m rule is not a probability and cannot activate this sizing path.
  The margin cap scales with current equity ($40 on $100, $400 on $1,000).
  No production config was changed and no exchange-equivalence claim is made.
- `backtest.funding_rate=0.0`; default maker/taker/slippage 0.0004/0.0006/0.0005
  in `BacktestConfig`, while `config/measured_costs.json` records
  0.0002/0.0005/0.0003.

## 4. Feedback loop and Hermes boundary

### 4.1 In-repo state

The git tree contains **no** `feedback_loop.py`, `trade_feeder.py`, Hermes
client, webhook env handling, or `trade_feedback_outbox.jsonl` references. The
production feedback loop therefore lives outside this repository
(server-reported paths under `~/agents-lab/state/feedback` and
`~/agents-lab/state/webhook.env`, not accessed).

### 4.2 External local copies found (read-only, redacted)

Local Downloads copies (outside repo, untouched) were inspected with URLs and
credential patterns redacted:

- `feedback_loop.py` (6,502 bytes): older offline stdlib version; no
  `load_webhook_url`, constructor takes no `webhook_url`.
- `feedback_loop (1).py` (10,641 bytes): matches `trade_feeder.py`; adds
  `load_webhook_url`, HTTP POST to configured webhook for channel
  `trade-feedback`, and outbox fallback on error.
- `trade_feeder.py` (3,541 bytes): reads closed rows from `logs/decisions.csv`
  (filters `status == "closed"` and `exit_reason`, strategy prefix default
  `trend_sr_prob`, optional `--all-strategies`, `--since`, `--apply`, `--post`),
  records to `~/agents-lab/state/feedback` with `fed_ids.txt` dedupe.

Observed feedback data flow (external code, **not live-verified**):

```
logs/decisions.csv (closed trades)
  -> trade_feeder.py
  -> feedback_loop.Feedback.record_trade()
       append trades_learning.csv
       rebuild sources_scorecard.csv, avoid_patterns.json
       format exact message:
         "{WIN|LOSS} {symbol} {side} {pnl_r:+.2f}R (source {source_id}, setup {setup}). "
         "Source: n={n}, exp={expectancy_r:+.2f}R, status={status}, weight={weight}."
         + " AVOID {setup}|{symbol}|{side} ({kind})." or " No avoid rule for this pattern."
         + if insufficient_data: " Fewer than {min_n} trades: treat as noise."
  -> webhook #trade-feedback (URL from env or webhook.env, never printed)
     on any failure/no URL -> outbox JSONL {"channel","ts","text"}
```

Gaps in the external version: no durable per-event ID, no per-event delivery
state/attempt count, no retry schedule, and failures are only implicitly
represented by an outbox line; `last_delivery` is process-local. The
production `feedback_loop.py`/`trade_feeder.py` and installed state are
**UNKNOWN / REQUIRES ACCESS**. No webhook request was sent, and no server file
was edited.

### 4.3 Safe offline outbox helper added in this audit

`core/feedback_outbox.py` (not wired to production) provides an append-only
JSONL event journal with:

- stable content-addressed event IDs (`make_event_id`, SHA-256 of
  channel/timestamp/text) and caller-supplied IDs;
- exact preservation of message `text`, `channel`, and `created_ts`
  (no reformatting/normalization);
- per-event status (`pending`, `in_flight`, `delivered`, `failed`,
  `delivery_unknown`, `legacy_unknown`),
  attempt count, timestamp, sanitized error label (URLs redacted, exception
  class only);
- process locks serialize attempts. Only a sender raising `DeliveryNotSent`
  certifies a safe retry. Other exceptions and interrupted attempts remain
  unknown until externally reconciled. Receiver-side idempotency is required
  for exactly-once visible delivery;
- `migrate_legacy_outbox` to copy legacy `{"channel","ts","text"}` lines into a
  new journal without touching the original, marked `legacy_unknown` so they
  are not auto-resent;
- no network I/O and no credential/URL reads; callers inject a sender.

### 4.4 Hermes runtime

No Hermes code, config, install script, or runtime state exists in this
repository/workspace that can be inspected safely. Hermes integration is
therefore **UNKNOWN / REQUIRES ACCESS** and was left untouched; no Hermes run
or automatic deployment/model replacement was attempted.

## 5. Evolution and offline research architecture

- `evolve/splits.py`: calendar-month partitions from date bounds; search = first 10, validation = months 11–12, holdout = final 2. The partition loader reads permitted row ranges and preceding warmup rows. This is an application-level boundary: the complete local history remains readable to same-user candidate code, and no OS sandbox seals holdout access. The coverage validator checks the history and selected windows.
- `evolve/gates.py` (frozen): `validation_verdict` enforces ≥300 validation
  trades, Bonferroni-adjusted CI lower bound > 0, majority positive validation
  months and symbols, positive validation expectancy at 1.5× costs, and
  positive search expectancy.
- `evolve/ledger.jsonl`: append-only audit ledger; 21 candidate records, all
  `failed`; latest `evolve_0021` recorded 2026-12-04 (search 741 trades,
  −42.12 bps/trade, adjusted CI [-72.02, -8.78]; validation 121 trades < 300,
  +4.06 bps/trade, CI crosses zero, 1/2 positive months). No candidate passed;
  `config/paper_candidates.json` absent.
- `core/trend_sr_prob.py` is an isolated research model (support/resistance
  zones, features, logistic win-probability model, fixed-cost simulation).
  `core/trend_sr_live.py` is the paper-only wrapper; `trend_sr_sizing.py`
  (including 7×–30× opt-in range) and `trend_sr_early_exit.py` are opt-in and
  default off. None are wired into the default live path.
- `scripts/replay_paper_exits.py` replays closed-bar paper exit logic offline;
  audit additions add opt-in realistic accounting flags. Stop-loss PnL uses the reference price and charges slippage once. Replay outputs must be outside the repository.
- HTF context and mark selection validate completed candles at the decision
  time. Future and forming rows do not affect earlier results. Unplaceable
  timestamps fail closed. Replay and history-fetch outputs must be outside
  the repository, with safe filenames and no network-share destinations.
- Server-reported production `trend_sr_prob` settings (unverified): $50 equity,
  $0.50 stop risk, cycle 4760, max hold 525600 min, early exit 1R, stagnation
  6h, ±0.25R. No production config touched.

## 6. Component classification

| Component | Classification | Evidence / notes |
|---|---|---|
| `main.py` orchestration, `core/exchange.py`, `risk_manager.py`, `fills.py`, `state.py`, `strategies.py`, `strategy_engine.py`, `indicators.py` | **IMPLEMENTED AND VERIFIED** (repo snapshot; static audit) | Tracked code and tests exist; not executed against server in this audit; production server active is server-reported |
| `core/backtester.py`, `candle_cache.py`, `walk_forward.py`, `scripts/parity_replay.py`, `paper_report.py`, `journal_report.py` | **IMPLEMENTED AND VERIFIED** (repo snapshot; static audit) | Existing repo tooling; no backtests/parity runs performed |
| `evolve/` package, frozen gates/splits, ledger | **IMPLEMENTED AND VERIFIED** (repo snapshot; read-only) | 21 failed entries; guardrails unmodified; no evolve cycle run |
| `strategies/candidates/*`, `gen_08_v3` | **EXPERIMENTAL** | Research candidates; none promoted (`paper_candidates.json` absent) |
| `core/trend_sr_prob.py`, `trend_sr_live.py`, `trend_sr_sizing.py`, `trend_sr_early_exit.py` | **IMPLEMENTED BUT NOT LIVE-INTEGRATED** | Isolated paper/research components; opt-in flags default off; production usage server-reported only |
| `core/gru_predictor.py`, `core/ml_optimizer.py`, `models/*` | **IMPLEMENTED BUT NOT LIVE-INTEGRATED** | Optional GRU filter default disabled; assets tracked locally |
| `core/websocket_feed.py` | **EXPERIMENTAL** | README notes unfinished duplicate definitions/no connect-disconnect; not integrated |
| `run_backtest.py`, `app_dashboard.py` | **IMPLEMENTED BUT NOT LIVE-INTEGRATED** | Standalone script/dashboard; not part of trading loop |
| `degen/` | **EXPERIMENTAL** (observation-only) | No network source, no order/wallet code |
| `core/htf_context.py` | **IMPLEMENTED BUT NOT LIVE-INTEGRATED** | Strict completed 1H/4H/1D bridge from 5m bars; offline tests pass; not called by live loop |
| `core/data_coverage.py`, `scripts/coverage_report.py` | **IMPLEMENTED BUT NOT LIVE-INTEGRATED** | Offline coverage/thin-symbol report; generated `reports/coverage_2026-12-25.*` |
| `core/replay_accounting.py`, realistic flags in `scripts/replay_paper_exits.py` | **IMPLEMENTED BUT NOT LIVE-INTEGRATED** | Opt-in liquidation/funding/MTM equity/margin; legacy options remain opt-in; reference-price stop accounting corrected |
| `core/hold_diagnostics.py`, `scripts/hold_funnel_report.py` | **IMPLEMENTED BUT NOT LIVE-INTEGRATED** | Offline read-only HOLD/skip funnel diagnostics from decision CSV; tests use fixtures (no production log locally) |
| `core/feedback_outbox.py` | **IMPLEMENTED BUT NOT LIVE-INTEGRATED** | Offline durable outbox library; tests pass; no network; production loop untouched |
| Server feedback loop / `trade_feeder.py` / webhook installation | **UNKNOWN / REQUIRES ACCESS** | Local Downloads copies inspected read-only; actual server state/wiring unverified |
| Hermes runtime / agents-lab automation | **UNKNOWN / REQUIRES ACCESS** | No repo code; not inspected; untouched |
| Production server `trend_sr_prob` paper run, state JSON, decision journal, outbox, model `models/trend_sr_prob_model.json`, server reports/scripts | **REQUIRES ACCESS** (server-reported) | Paths/status reported only; not read or modified locally |
| Thin-coin server data (RIVER, EDEN, JELLYJELLY, POWER, GRAM, USELESS) | **REQUIRES ACCESS** (missing locally) | Local report shows `missing_data`; no fabrication |
| Historical reports in `reports/`, `reports_smoke/` | **IMPLEMENTED AND VERIFIED** (preserved snapshots) | Dated artifacts; not current performance evidence; untouched |
| `day_trading/`, `day-trader-tests/`, `.claude/skills/` | **EXPERIMENTAL** (separate project) | Out of scope; untouched |

## 7. Data flows and known gaps

- **Candle data:** tracked 5m CSVs only locally; production/server histories
  not present. `core/candle_cache.py` supports paging long histories; tests not
  run here.
- **Thin coins:** local coverage report confirms 9 covered symbols and 6
  missing expected thin symbols. Coverage checks complete calendar months and UTC
  base-step checks; never fabricates candles.
- **HTF context:** `compute_htf_context(df5, asof, required=("1h","4h","1d"))`
  resamples completed 5m bars into completed 1H/4H/1D candles with strict UTC
  alignment and rejects stale/incomplete context (`HTFContextError`). Offline
  only, not wired into decisions.
- **Whale tracking:** removed from code, configuration, strategy selection, and replay.
- **Replay accounting:** closed-bar engine plus optional mark-to-market equity,
  isolated-margin liquidation (gap-through fills at bar open; liquidation level
  within bar), signed/conservative funding, and fee/slippage costs; legacy
  default path remains byte-compatible in behavior/outputs.
- **Decision/HOLD diagnostics:** parses `logs/decisions.csv` read-only, maps
  status strings to funnel categories (skip/cost/risk/sizing/execution/etc.),
  breaks down `strategy_skip_reasons` on HOLD and all rows, reports malformed
  JSON/missing fields explicitly, and never writes the log.
- **Signal-stage diagnostics:** `main.py` records ordered JSON events per
  evaluation. `scripts/signal_funnel_report.py` summarizes stage pass/fail/not
  evaluated counts, probability distributions by symbol/engine/side, and
  rejections by symbol/direction/strategy/engine/setup/stage/reason.
  A model probability is not considered calibrated without independent
  chronological out-of-sample evidence. The report does not infer a model
  output from `signal_confidence` on HOLD rows. Trend/S-R events separately
  record directional trend-filter rejections, zone clustering/validity, sweep
  reclaim, breakout confirmation, stop geometry, opposing-zone clearance, and
  the immediate-only setup expiry policy. The offline countertrend experiment
  cannot be requested by the live decision path.
- **Unresolved/unverified:** server production runtime behavior, Hermes wiring,
  feedback delivery state, live model, server thin-coin data, and production
  deployment state remain unverified. No automatic deployment/model replacement
  was attempted.
