# Phase 1–5 completion review

## A. Executive summary

The separate review workspace contains corrections to strategy context, risk
estimates, research identity and promotion, and local feedback handling.
Several requirements remain incomplete. This work has not been independently
verified. No profitability or live readiness has been established.

The repository is based on `7fcac494d4776116a93b91a7d8a16ffd74801764`.
The working tree contains earlier phase work and the current corrections.
The inventory below is relative to that commit and includes pre-existing work.

## B. Defect matrix

Status describes the local implementation and available evidence. Test names
refer to files under `tests/` unless otherwise stated.

| ID | Original issue | Correction and files | Evidence | Status and limitations |
|---|---|---|---|---|
| D01 | Macro and entry signals mixed | Separate daily, 4H, 1H and 5M roles in `core/trend_sr_prob.py` | `test_trend_sr_prob.py`, `test_trend_sr_live.py` | Implemented. Daily direction uses a three-day mean. |
| D02 | Sweep, breakout and volume conflated | Causal 5M event and independent volume check in `core/trend_sr_prob.py` | Strategy and causality tests | Implemented. OHLCV cannot establish actual stop executions. |
| D03 | Strict HTF bridge disconnected | Paper wrapper validates with `core/htf_context.py` | `test_htf_context.py`, live wrapper tests | Partial. Strategy computes its own causal resamples after bridge validation. |
| D04 | Repeated touches inflated zones | Bound clustering and separate retests in `core/trend_sr_prob.py` | Strategy tests | Implemented with heuristic separation. |
| D05 | Volume proxy presented as whale activity | `core/market_flow.py`, `core/whale_flow.py`, optional gate in `core/trend_sr_live.py` | `test_phase15_completion.py`, `test_whale_flow.py` | Partial. Source-aware interface and unavailable states exist. No real feed or historical flow calibration. Transfers are nondirectional. |
| D06 | Target probability treated as win probability; fallback accepted | Fitted model checks and conditional non-target return in `core/trend_sr_live.py`, `core/trend_sr_prob.py`, training and replay scripts | Model and strategy tests | Partial. Target-first EV is distinguished from win rate. Fresh side-specific calibration and out-of-sample evidence remain. |
| D07 | Synthetic entry hides gaps | Quote and geometry checks in `core/trend_sr_live.py`, `main.py`, `core/exchange.py` | `test_trend_sr_sizing.py`, live wrapper tests | Partial. Paper quote is a reference, not a guaranteed full-size fill. The feature wrapper still appends synthetic bars after the decision. |
| D08 | Symmetric liquidation estimate | Shared side- and cost-aware boundary in `core/trend_sr_sizing.py`, `core/replay_accounting.py`, `core/exchange.py`, `core/adaptive_leverage.py` | `test_d08_liquidation.py`, adaptive and sizing tests | Local correction tested. Exchange-exact tiers and liquidation remain unverified. |
| D09 | Inverse short returns | Signed price difference divided by entry in `core/trend_sr_prob.py` | `test_d09_linear_pnl.py` | Existing correction preserved and retested. |
| D10 | Inconsistent timestamps | UTC normalization and strict grid checks in strategy and HTF bridge | `test_htf_context.py`, `test_phase5_consumer_gates.py` | Local tests cover current installed pandas. Other versions need a matrix. |
| D11 | Exit capital released at bar open | Exit timestamp now reflects completed 5M bar in `core/trend_sr_prob.py` | Strategy and replay tests | Implemented for OHLC simulation. |
| D12 | Sizing uses mismatched entry | Replay uses entry open throughout `scripts/replay_paper_exits.py` | `test_replay_paper_exits.py`, accounting integration | Implemented. |
| D13 | Open losses bypass risk limits | Completed-bar risk observations and fail-closed marks in portfolio and replay | `test_phase15_completion.py`, replay accounting tests | Partial. Completed closes miss intrabar extremes. Final open-position path is not a tick-level risk simulation. |
| D14 | Validation/read race | Immutable byte snapshots in `core/research_data.py`, `evolve/splits.py`, `evolve/evaluate.py` | `test_phase5_consumer_gates.py`, Evolve tests | Implemented for validated consumers. Large files require memory and disk. |
| D15 | Holdout and warmup isolation | Partition bounds and grid validation in `core/research_data.py`, `evolve/splits.py` | Data coverage and consumer-gate tests | Partial. Full local histories remain readable and generic holdout access exists. No OS isolation. |
| D16 | Promotion accepted recorded failures | Require passing bound holdout in `evolve/__main__.py` | `test_evolve_cli.py` | Local gate implemented. |
| D17 | Candidate identity changes between stages | Hash source and data, compare settings and check paper registry source binding in Evolve and `core/strategies.py` | Evolve tests | Implemented for the local workflow. Registry and ledger are trusted local files. |
| D18 | Holdout check-then-append race | Locked reservation in `evolve/ledger.py` | `test_phase15_completion.py`, `test_evolve_ledger.py` | Implemented for cooperating writers on local filesystem. |
| D19 | Fixed temporary journal overwritten | In-memory journal summary in `evolve/propose.py`, stream support in `scripts/journal_report.py` | `test_evolve_propose.py` | Implemented. |
| D20 | Median geometry hides outliers | Per-trade geometry checks in `evolve/evaluate.py` | `test_evolve_evaluate.py`, Evolve tests | Implemented. |
| D21 | Impossible feedback transitions accepted | Validate status and attempt transitions in `core/feedback_outbox.py` | `test_feedback_outbox.py`, phase 2 regressions | Implemented for local journal. |
| D22 | No receiver deduplication contract | Ambiguous sends stop automatic retries in `core/feedback_outbox.py` | Feedback and process-concurrency tests | Partial. Receiver idempotency and reconciliation need an actual transport contract. |
| D23 | Trial adjustment and bootstrap overstate evidence | Count all recorded trials, resample UTC-day blocks in `evolve/evaluate.py` | Evolve evaluation and CLI tests | Partial. Dependence across days and unrecorded trials remain possible. |
| D24 | Import creates logs | Explicit CLI logging initialization in `main.py` | Import and safety tests | Implemented. |
| D25 | Mixed day-trading discovery | Separate test root via `pytest.ini`; deterministic clock fixture in `day_trading/tests/test_entry.py` | Separate day suite and explicit root collection | Partial. Explicit root discovery still has 23 errors from missing package layout and conflicting trees. |
| D26 | Historical artifacts lack reproducible provenance | New training metadata in `core/research_provenance.py`, `scripts/train_trend_sr_prob.py` | `test_phase15_completion.py` | Partial. New models carry hashes and settings. Historical artifacts and complete trade archives were not reconstructed. |
| D27 | Stale and incomplete paper data accepted | Strict grid, timestamp and freshness validation in `core/htf_context.py`, `core/trend_sr_live.py` | HTF and live wrapper tests | Implemented on paper strategy path. |
| D28 | Generic frame/cache APIs bypass coverage | Formal validated search-window methods in `core/backtester.py`, `core/walk_forward.py` | Consumer-gate tests and existing backtester tests | Partial. Generic APIs remain available for exploratory use. |
| D29 | Invalid numerical model values accepted | Fitted, dimensions, finite values, positive scales and feature version checks in `core/trend_sr_live.py` | Model and live wrapper tests | Implemented. Training provenance is not independently attested. |
| D30 | Documentation obscured connection status | Updated `README.md`, `SYSTEM_ARCHITECTURE.md` | Manual review | Current notes added. Earlier audit snapshot retained. |

## C. Strategy architecture

Completed daily direction and four-hour regime constrain hourly zones.
Five-minute events distinguish a sweep and reclaim from a breakout, with
volume confirmation checked separately. These are price-based inferences.
The optional flow interface accepts observed executions, book depth, open
interest, funding and transfers with source and timestamp information.
Only aligned execution and depth observations produce directional inference.
The default has no flow feed. Model features remain neutral for flow unless
the model is explicitly retrained with a compatible feature contract.

The fitted model estimates target-first probability. Expected value includes
the training estimate of non-target returns. Position sizing applies risk,
notional, margin and liquidation checks. Paper entry checks an executable
quote against the stop and target. The quote is not a guaranteed fill.
HOLD reasons are recorded for the paper strategy and summarized by the
offline diagnostics.

## D. File inventory

The complete Git status inventory follows in section K. Modified and untracked
files include work from earlier phases. Untracked historical reports are
preserved. No claim is made that every listed file was created in this batch.

## E. Test evidence

See the final test results in section L. Tests used a local file-based launcher
with network connections blocked, dotenv disabled and a temporary paper-state
database outside the workspace. Test temporary directories were separate from
the repository. No production services were used.

## F. Research integrity

Validated consumers bind their read to a snapshot and chronological windows.
Evolve checks source and dataset hashes across stages and reserves a single
holdout attempt under a local lock. The local account can still read the
underlying full history. This is not a sealed holdout security boundary.
Historical reports remain unchanged and are not reproducible from this work
alone. New training metadata includes data and source hashes, settings,
versions and the deterministic training window. A complete archived dataset,
model, per-trade output and environment are still needed for full reproduction.

## G. Production readiness

Live readiness has not been established. The primary strategy remains
paper-only. No exchange-exact risk model, external flow integration, verified
receiver deduplication, or fresh independent out-of-sample study was run.
Liquidation estimates omit exchange-specific maintenance tiers and exact
settlement timing. Public quote freshness and order-book depth do not guarantee
execution. Research results do not establish profitability.

## H. Git and safety

No commit, push, merge, deployment or production interaction was performed.
No historical research evidence was deleted. No live trading was enabled.
The separate review worktree retains the existing modifications. The original
outer workspace and production were not modified by this work.

## I. Remaining work

1. Establish a trusted isolated holdout service or equivalent access control.
2. Validate real public flow adapters, timestamps, liquidity and impact
   measurements, and train and evaluate flow features on suitable data.
3. Produce fresh side-specific calibration, uncertainty and out-of-sample
   results without tuning on the holdout.
4. Validate KuCoin contract sizes, margin tiers, mark prices, fee schedules,
   funding settlement and liquidation behavior against exchange specifications.
5. Define receiver idempotency and reconciliation, including ambiguous sends.
6. Archive complete reproducibility bundles for new formal research.
7. Resolve separate day-trading package layout and root collection errors.
8. Review the synthetic live feature bridge, intrabar risk uncertainty and
   exploratory API boundaries before claiming full completion.

## J. Verdict

**PHASES 1–5 PARTIALLY COMPLETE — BLOCKERS REMAIN.**

Wait for human review. Phase 6 has not begun.

## K. Git inventory

The following is `git status --short` at the end of the review. No staged
changes were introduced. The untracked report files include preserved work
from previous phases.

~~~text
 M README.md
 M core/adaptive_leverage.py
 M core/backtester.py
 M core/exchange.py
 M core/strategies.py
 M core/trend_sr_live.py
 M core/trend_sr_prob.py
 M core/trend_sr_sizing.py
 M core/trend_sr_whale_proxy.py
 M core/walk_forward.py
 M day_trading/tests/test_entry.py
 M evolve/__main__.py
 M evolve/evaluate.py
 M evolve/ledger.py
 M evolve/propose.py
 M evolve/splits.py
 M main.py
 M scripts/fetch_trend_sr_history.py
 M scripts/generate_baseline_report.py
 M scripts/journal_report.py
 M scripts/parity_replay.py
 M scripts/replay_paper_exits.py
 M scripts/research_trend_sr_leverage.py
 M scripts/research_trend_sr_prob.py
 M scripts/train_trend_sr_prob.py
 M tests/test_baseline_report.py
 M tests/test_evolve_cli.py
 M tests/test_evolve_cycle_naming.py
 M tests/test_evolve_propose.py
 M tests/test_mtf_strategy.py
 M tests/test_replay_paper_exits.py
 M tests/test_trend_sr_live.py
 M tests/test_trend_sr_sizing.py
?? CLEANUP_REPORT.md
?? IMPLEMENTATION_REPORT.md
?? PHASE2_CORRECTION_REPORT.md
?? PHASE4_CORRECTION_REPORT.md
?? PHASES_1_5_COMPLETION_REPORT.md
?? SYSTEM_ARCHITECTURE.md
?? core/data_coverage.py
?? core/feedback_outbox.py
?? core/hold_diagnostics.py
?? core/htf_context.py
?? core/market_flow.py
?? core/replay_accounting.py
?? core/research_data.py
?? core/research_provenance.py
?? core/whale_flow.py
?? pytest.ini
?? reports/coverage_2026-12-25.csv
?? reports/coverage_2026-12-25.md
?? reports/offline_research_2026-12-25.md
?? scripts/coverage_report.py
?? scripts/hold_funnel_report.py
?? tests/evolve_review_helpers.py
?? tests/test_d08_liquidation.py
?? tests/test_d09_linear_pnl.py
?? tests/test_data_coverage.py
?? tests/test_feedback_outbox.py
?? tests/test_hold_diagnostics.py
?? tests/test_htf_context.py
?? tests/test_phase15_completion.py
?? tests/test_phase2_regressions.py
?? tests/test_phase4_research_fixes.py
?? tests/test_phase5_consumer_gates.py
?? tests/test_replay_accounting.py
?? tests/test_replay_accounting_integration.py
?? tests/test_whale_flow.py
~~~

## L. Test evidence

The final crypto run used a file-based launcher because Windows process
spawning cannot re-import a launcher supplied through standard input.
The launcher disabled socket connections and dotenv, set the paper database
to a new temporary directory, and called pytest with `-q -p no:cacheprovider
--basetemp <temporary-directory>/pytest --tb=short`.

- `python -B <launcher> tests` — **761 passed**, 227 warnings, 685.25 seconds.
  Warnings include deprecated `datetime.utcnow()` and pandas in-place
  `set_index`. No failures or collection errors in this scoped run.
- `python -B <launcher> tests/test_phase15_completion.py tests/test_phase5_consumer_gates.py tests/test_phase2_regressions.py tests/test_replay_paper_exits.py tests/test_trend_sr_sizing.py tests/test_adaptive_leverage.py tests/test_evolve_cli.py tests/test_replay_accounting_integration.py tests/test_d08_liquidation.py tests/test_d09_linear_pnl.py`
  — **164 passed**, 8 warnings. This run preceded the last additional
  recovered-loss regression. That regression passed in the final full run.
- `python -B <launcher> tests/test_phase15_completion.py` — **6 passed**.
- `python -B -` with the same isolation and
  `pytest.main(["day_trading/tests", "-q", "-p", "no:cacheprovider",
  "--basetemp", <temporary-directory>/pytest, "--tb=short"])`
  — **315 passed**, 46.42 seconds.
- `python -B <launcher> --collect-only .` — **772 collected, 23 errors**,
  exit 2. Twenty-two errors refer to missing day-trading skill paths in the
  combined root layout. One is a duplicate `test_repo` import name.
  Explicit root collection therefore does not pass.
- `python -B -X pycache_prefix=<temporary-directory> -m compileall -q core evolve scripts tests main.py`
  — exit 0.
- `python -B main.py --help`, `python -B scripts/train_trend_sr_prob.py --help`,
  `python -B scripts/replay_paper_exits.py --help`,
  `python -B scripts/coverage_report.py --help`,
  `python -B scripts/hold_funnel_report.py --help`,
  `python -B -m evolve --help` — all exit 0.
- `git diff --check` — exit 0.

An earlier broad run produced 753 passed and 2 failed. One failure was the
standard-input launcher under Windows multiprocessing. The other exposed
research validation occurring after candidate lookup. Both were corrected
before the final run. An intermediate focused run also exposed fixtures
without executable quotes or open-position marks. Those fixtures were
updated to provide the required data and their assertions were retained.

The launcher called `pytest.main` with the options above after setting
`socket.socket.connect` and `socket.create_connection` to functions that
raise, setting `PYTHON_DOTENV_DISABLED=1`, and calling
`core.state.set_database` with the temporary paper database path. The
network restriction applies to that test process. Evolve's evaluator also
uses its own network-disabled child process. No exchange or receiver
integration tests were performed.
