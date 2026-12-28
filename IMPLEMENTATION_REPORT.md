> Phase 4 update: Historical results below describe the earlier audit. Current split eligibility requires complete selected windows and valid OHLCV. HTF and mark validation uses completed point-in-time data. Replay output is restricted to external directories. See PHASE4_CORRECTION_REPORT.md.

# Implementation Report — Audit & Safety Hardening (2026-12-25)

Worktree: `C:\Users\webdeveloper\trading-bot-audit-dev`
Branch: `feat/server-audit-safety-hardening` (based on `origin/main` `5c9e2f8`)
Status: all changes remain **uncommitted/untracked**; nothing was pushed,
merged, deployed, or applied to the production server.

## 1. Summary

The audit delivered:

1. A system architecture and trust-boundary map (`SYSTEM_ARCHITECTURE.md`) with
   component classifications and explicit server-unverified boundaries.
2. Required offline enhancements (all additive, off by default, not wired into
   the live loop):
   - strict HTF completed-candle context bridge;
   - clean whale-flow provider interface with neutral default and offline
     volume-shock proxy;
   - thin-history/symbol coverage reporting;
   - realistic opt-in replay accounting (unrealized equity/margin, liquidation,
     funding, costs);
   - HOLD/skip-funnel diagnostics over the decision journal schema;
   - durable feedback outbox helper (event IDs, delivery state, failed-event
     retention, exact message preservation).
3. Reproducible offline artifacts:
   - `reports/coverage_2026-12-25.md` / `.csv`
   - `reports/offline_research_2026-12-25.md` (preserves negative results)
4. Targeted offline tests covering every new/changed module and the opt-in
   replay flags: **57 passed, 1 warning** (see §4).

No production state, live model, journal, outbox, historical reports/backups/
ledger/datasets, server files, tmux sessions, or services were read or modified.
Secrets were not read or printed; no webhook requests were sent; no backtests,
evolution cycles, Hermes runs, or deployments were executed.

## 2. Changes by file

All files below are new/untracked except `README.md` (updated additively at the
end). Existing tracked files, including `evolve/gates.py`, `evolve/splits.py`,
`evolve/ledger.jsonl`, and `config/settings.py`, are unchanged.

### 2.1 New core modules

| File | Purpose |
|---|---|
| `core/htf_context.py` | Builds completed 1H/4H/1D context from 5m bars with strict UTC alignment, contiguous-bar completeness, finite/OHLC validation, staleness rejection (`HTFContextError`), `require_htf_context`, and snapshot summary. Uses `as_unit("ns")` for pandas 3.x-safe integer timestamp math. |
| `core/whale_flow.py` | `WhaleSignal` + `WhaleFlowProvider` interface with explicit statuses (`available`, `unavailable`, `stale`, `invalid`, `error`); `NeutralWhaleProvider` default, `StaticWhaleProvider`, `LegacyWhaleFlowProvider`, `VolumeShockWhaleProvider` / `volume_shock_scores` (causal volume-shock proxy) and `provider_coverage`. No network or fabricated whale data. |
| `core/trend_sr_whale_proxy.py` | Upstream `VolumeShockWhaleFlow` retains its `WhaleFlow` inheritance and delegates scoring to the shared offline provider. |
| `core/data_coverage.py` | Read-only timestamp and OHLCV validation, complete UTC calendar months, explicit missing and invalid history classifications, and Markdown/CSV rendering. |
| `core/replay_accounting.py` | Pure accounting helpers: `ReplayAccountingConfig`, `liquidation_distance`, `liquidation_price`, `liquidation_breach` (gap-open vs intrabar), `funding_cost` (signed/cost/none, prorated per 8h), `unrealized_pnl`, `OpenPosition`, `AccountSnapshot`, `mark_price_at`, `account_snapshot` (marked equity, used/available margin, gross exposure, unpriced detection). |
| `core/hold_diagnostics.py` | Read-only decision-log funnel analysis: `classify_status`, `classify_strategy_reason`, `parse_skip_reasons` (malformed JSON tolerated and reported), `analyze_decisions`, `read_decisions_csv`, `render_markdown`, `render_csv`; tracks HOLD rows, skip stages, per-symbol/per-strategy breakdowns, top exact reasons. |
| `core/feedback_outbox.py` | Offline append-only journal with stable IDs, process locking, in-flight and unknown states, certified-unsent retries, and atomic legacy migration. Ambiguous attempts require reconciliation. No network I/O. |

### 2.2 New/updated scripts

| File | Purpose |
|---|---|
| `scripts/coverage_report.py` | CLI for thin-coin coverage report; optional `--out`/`--csv` refuse to overwrite existing files. Input `--data`, `--expect-symbols`, thresholds. |
| `scripts/hold_funnel_report.py` | CLI for offline HOLD/skip funnel Markdown/CSV from `--decisions`; read-only on log; refuses overwrite; returns 2 when the decision file is absent. |
| `scripts/replay_paper_exits.py` | Offline paper-exit replay copied from clean reference `trading-bot-clean` and extended with **opt-in** accounting flags: `--realistic-accounting` (umbrella), `--unrealized-equity`, `--simulate-liquidation`, `--funding-rate` (default 0), `--funding-mode {signed,cost,none}` (default signed), `--maintenance-margin` (default 0.01). Ledger unchanged; accounting defaults remain opt-in and stop slippage is charged once; `run_unit_trade` accepts optional keyword-only `leverage`, `maintenance_rate`, `funding_rate`, `funding_mode`; `portfolio_replay` marks open positions on completed bars and skips fail-closed (`unpriced_open_position`); summary adds `funding_net`/`liquidated_count` only when present. |
| `scripts/fetch_trend_sr_history.py` | Offline-only KuCoin public history fetcher copied from clean reference; not executed (no network calls in audit). |

Phase 2 replay uses the same maintenance, cost and funding assumptions for
sizing and liquidation. When a bar touches liquidation, liquidation takes
precedence because OHLC cannot establish execution order. Gap-through
liquidation fills at the bar open.
Isolated-margin loss is capped at posted margin (`entry / leverage`) on
liquidation.

### 2.3 New tests

- `tests/test_htf_context.py`
- `tests/test_whale_flow.py`
- `tests/test_data_coverage.py`
- `tests/test_replay_accounting.py`
- `tests/test_replay_accounting_integration.py`
- `tests/test_hold_diagnostics.py`
- `tests/test_feedback_outbox.py`
- `tests/test_replay_paper_exits.py`

### 2.4 Generated reports and docs

- `reports/coverage_2026-12-25.md` / `.csv`
- `reports/offline_research_2026-12-25.md`
- `SYSTEM_ARCHITECTURE.md`
- `IMPLEMENTATION_REPORT.md` (this file)
- `CLEANUP_REPORT.md`
- `README.md` (audit section / snapshot updates)

## 3. Requirement traceability

| Requirement | Implementation / evidence |
|---|---|
| Audit production system, feedback loop, Hermes runtime, offline research, server state | `SYSTEM_ARCHITECTURE.md` maps local code, external feedback copies (read-only, redacted), server-reported state, and classifications; `CLEANUP_REPORT.md` records isolation/preservation. |
| Never kill/restart/modify production, state, journal, outbox, reports/backups/ledger/datasets/model | No production paths exist locally; no server access used; tracked historical files, gates/splits/ledger untouched; `config/settings.py` untouched. |
| Do not read/expose secrets or send real webhook tests | Only code files inspected; URLs/credentials redacted; no network requests/tests to real webhooks; feedback outbox tests use local callables only. |
| Preserve feedback message semantics; durable event IDs/delivery state; retain failed events | External message format documented verbatim in architecture §4.2; `core/feedback_outbox.py` preserves exact `text`/channel/timestamp, derives stable event IDs, records delivery/failure/attempts, retains failed events, and migrates legacy lines without rewriting. Production integration remains UNKNOWN/REQUIRES ACCESS. |
| Work only in isolated worktree; production server untouched | Worktree `trading-bot-audit-dev` at `5c9e2f8`; no push/merge/reset/fetch; production server reported on `main` `5c9e2f8` untouched. |
| HTF context bridge (1H/4H/1D completed, strict alignment, reject stale/incomplete) | `core/htf_context.py` + `tests/test_htf_context.py`; not wired into live loop. |
| Clean whale-flow provider interface | `core/whale_flow.py` and the upstream-compatible proxy + `tests/test_whale_flow.py`; neutral default, explicit statuses, offline volume-shock proxy, coverage reporting. |
| Thin-coin coverage reporting | `core/data_coverage.py`, `scripts/coverage_report.py`, `tests/test_data_coverage.py`; generated `reports/coverage_2026-12-25.*` (9 ok, 6 missing; RIVER/EDEN/JELLYJELLY/POWER/GRAM/USELESS marked `missing_data`, no fabricated candles). |
| Realistic replay accounting (liquidation, funding, unrealized equity/margin, costs) | `core/replay_accounting.py` + opt-in flags/kwargs in `scripts/replay_paper_exits.py`; tests in `test_replay_accounting.py`, `test_replay_accounting_integration.py`, `test_replay_paper_exits.py`; legacy options remain opt-in; stop PnL now uses reference-price accounting. |
| HOLD-funnel diagnostics | `core/hold_diagnostics.py`, `scripts/hold_funnel_report.py`, `tests/test_hold_diagnostics.py`; parses actual `main.py`/`strategy_engine.py` status and `strategy_skip_reasons` schema; read-only; no production log present locally. |
| Preserve negative research results | `reports/offline_research_2026-12-25.md` preserves server-reported Control (−$0.85 / −0.159R / 40%), Volume-shock (−$1.05 / −0.244R / 37.5%), Random (mean −$0.22 / −0.24R), 21 failed evolution candidates (evolve_0021 metrics), local `trend_sr_report.txt` negative findings, and states clearly they are unverified/not re-run. |
| Document server vs upstream HEAD; classify components; don't fabricate unavailable data/integrations | `SYSTEM_ARCHITECTURE.md` §1, §6, §7; local ref `5c9e2f8` vs remote `main` `7fcac494...`; classifications include UNKNOWN/REQUIRES ACCESS and missing data. |
| Preserve server untracked files | Server-reported untracked artifacts (`models/trend_sr_prob_model.json`, four `paper_report_2026*.txt`, `scripts/research_trend_sr_tf.py`) not accessed/deleted/overwritten; recorded in `CLEANUP_REPORT.md`. |
| Hermes integration only if verified, else UNKNOWN & untouched | Hermes is **UNKNOWN / REQUIRES ACCESS**; no code/integration changes and no Hermes runs. |
| No auto production deployment or model replacement | None performed; all enhancements uncommitted/untracked and offline-only. |
| No backtests/evolve cycles/Hermes/full test suite in the original audit | Only targeted offline unit tests and read-only coverage scan run; no backtest/evolve/Hermes/full-suite runs. |

## 4. Verification commands and results

Environment: Python 3.14.7, pandas 3.1.0, numpy 2.4.2, pytest 9.2.0 (Windows).
Pytest temp directory redirected to avoid Windows cleanup `PermissionError`:

```powershell
python -m pytest tests/test_htf_context.py tests/test_whale_flow.py `
  tests/test_data_coverage.py tests/test_replay_accounting.py `
  tests/test_replay_accounting_integration.py tests/test_hold_diagnostics.py `
  tests/test_feedback_outbox.py tests/test_replay_paper_exits.py `
  -q --disable-warnings --basetemp 'C:\Users\webdeveloper\AppData\Local\Temp\opencode\pytest-audit'
```

Result: **57 passed, 1 warning in 95.87s**.

Coverage report generation (offline, tracked `data_kucoin`):

```powershell
python scripts/coverage_report.py --data data_kucoin `
  --expect-symbols RIVER/USDT EDEN/USDT JELLYJELLY/USDT POWER/USDT GRAM/USDT USELESS/USDT `
  --out reports\coverage_phase4_example_new.md --csv reports\coverage_phase4_example_new.csv
```

Result: 15 entries — ok=9, thin=0, missing=6; all 9 covered symbols 100.00%
coverage, 14 fully covered months, split-eligible; 6 expected thin symbols
`missing_data`.

Additional checks:
- `tests/test_trend_sr_prob.py --collect-only` => 7 tests collected (README's old "missing module" statement was stale; note updated).
- `git diff --stat` => the tracked README.md was modified; the remaining audit files were additive and untracked.
- No secrets or server state accessed; no network/webhook calls made.

## 5. Findings, limitations, and unresolved items

1. **Server access unavailable:** production paths (`/home/ubuntu/trading-bot`,
   `~/agents-lab`, tmux, state JSON, decision journal, outbox, server model,
   server reports/scripts, live service health) are server-reported only.
   Classifications remain **UNKNOWN / REQUIRES ACCESS**; live semantics were not
   verified.
2. **Git divergence:** local `origin/main` ref is `5c9e2f8`; remote `main`
   reports `7fcac494d4776116a93b91a7d8a16ffd74801764`. No sync was attempted.
   Owner should decide reconciliation before deploying any changes.
3. **HOLD diagnostics not run on production data:** no `logs/decisions.csv`
   exists locally. The CLI is ready for a read-only copy/server run after access
   is approved; tests use synthetic fixtures replicating the real schema.
4. **Feedback loop external:** local Downloads copies exist and differ
   (`feedback_loop.py` older without webhook support; `feedback_loop (1).py`
   newer matching `trade_feeder.py`). Production installed copy/wiring and
   delivery state are unverified. `core/feedback_outbox.py` is an offline
   reference, not integrated into the external server process; migration must
   be done deliberately by the owner after backup.
5. **Hermes unverified:** no repo code/config; unknown runtime and automation
   state; left untouched.
6. **Thin coins:** RIVER, EDEN, JELLYJELLY, POWER, GRAM, USELESS missing from
   local `data_kucoin`; no data fabricated. Server-side coverage remains
   unverified.
7. **GRU assets:** `models/crypto_gru_model.h5` and scaler are present and
   filter defaults off; TensorFlow availability/runtime was not tested.
8. **No production enhancements enabled:** realistic replay flags, new
   diagnostics, and feedback outbox are opt-in/offline only. Production
   `trend_sr_prob` config/leverage (including 7×–30× opt-in range in settings)
   was not changed or enabled.

## 6. Recommended next steps (require owner approval/access)

1. Back up production state/journal/outbox/reports first; run coverage and
   HOLD-funnel diagnostics read-only against server copies to validate their
   output without touching production files.
2. Reconcile local ref (`5c9e2f8`) with remote `main` (`7fcac494...`) through a
   reviewed merge/PR; do not deploy automatically.
3. If desired, integrate the durable feedback outbox into the server-side
   feedback loop with a reviewed migration of existing outbox lines and a
   fake-webhook test only; never send real test messages without approval.
4. Keep production model `models/trend_sr_prob_model.json` and existing paper
   session untouched; no automatic model replacement.
5. Add server untracked artifacts to owner-controlled backup/versioning before
   any cleanup.
