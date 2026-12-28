> Historical Phase 2 report. Phase 4 corrects the stop slippage calculation, validates required OHLCV and actual split windows, scopes timestamp checks to completed data and restricts replay output paths. See PHASE4_CORRECTION_REPORT.md for current results.

# Phase 2 correction report

## Scope and provenance

The correction copy is `phase2-correction`, detached at
`7fcac494d4776116a93b91a7d8a16ffd74801764` before the corrections.
The independent baseline is `phase2-audit-baseline`, detached at
`5c9e2f8cd6851771de2d19e79a8f6ed85d7e13e7` with the original audit's
uncommitted files copied into it. No commit, push, merge, deployment, production
access, tmux operation, exchange order or real webhook was performed.

The independent review was read in full. Source line references below refer to
its evidence. Historical reports and the original audit workspace were preserved.

## Findings and corrections

| Finding | Root cause and correction | Files and regression evidence |
|---|---|---|
| B-01 | The audit overlay replaced two upstream implementations. Start at the verified SHA, compare the replay diff, retain upstream replay behavior and add its opt-in accounting extensions. Preserve the shared fetch and replay-test files except for the specific fetch guard correction. | `core/trend_sr_whale_proxy.py`, `scripts/replay_paper_exits.py`, `scripts/fetch_trend_sr_history.py`; upstream replay tests retained. |
| B-02, D-01 | The alias lost upstream inheritance and helper semantics. Retain `VolumeShockWhaleFlow(WhaleFlow, VolumeShockWhaleProvider)` and delegate scoring to the common implementation. Normalize query time and reject incomplete or invalid hours. | `core/trend_sr_whale_proxy.py`, `core/whale_flow.py`, `tests/test_whale_flow.py`, `tests/test_phase2_regressions.py`; documentation corrected. |
| C-01 | Maintenance was read from two configurations. Synchronize replay configuration and cap leverage using the same isolated equity equation as the liquidation price, including entry/exit costs, liquidation fee and a conservative funding reserve. Reject unsafe plans and count liquidation-distance skips. Configure the buffer and fee through replay flags. | `core/replay_accounting.py`, `scripts/replay_paper_exits.py`, replay accounting tests and `tests/test_phase2_regressions.py`. |
| C-02 | State was checked outside a lock and before sending. Serialize across processes, persist in-flight before invoking the injected sender, and refuse automatic resend of delivered or unknown events. | `core/feedback_outbox.py`, `tests/test_feedback_outbox.py`, `tests/test_phase2_regressions.py`; concurrent processes, restart and post-send persistence failure tested. |
| C-03 | Timestamps were unchecked and migration appended duplicates. Validate finite numeric timestamps, detect conflicting IDs, deduplicate source events and atomically publish a separate journal. Repeating an identical migration returns existing records. | Outbox and regression tests above. Corrupt journals fail closed. `recover_journal` copies a valid prefix into a new file after a torn final append, preserving the source for reconciliation. |
| C-04 | Mark selection used row order. Select the latest completed timestamp and reject duplicate or stale marks. | `core/replay_accounting.py`, `tests/test_phase2_regressions.py`. |
| C-05 | Funding receipts were labelled paid and zero-rate mode activated extra output. Use signed `funding_net` and activate only for nonzero applicable funding. | Replay accounting and replay CLI, `tests/test_replay_accounting_integration.py`. |
| C-06 | Invalid CLI values escaped as exceptions. Convert validation errors to argparse errors. | `scripts/replay_paper_exits.py`. |
| C-07 | Real risk/reward, volume and orderbook statuses lacked mappings. Add explicit categories and retain unknown reasons and multiple reasons. Separate HOLD signals from rejected actionable signals. | `core/hold_diagnostics.py`, `tests/test_phase2_regressions.py` with actual status formats from `main.py` and `core/strategy_engine.py`. |
| C-08 | CSV omitted sections and Markdown hardcoded 20. Export full counts and per-key categories; apply the requested top count to Markdown. | `core/hold_diagnostics.py`, `scripts/hold_funnel_report.py` remains read-only, regression rendering tests. |
| C-09, D-06 | Coverage counted off-grid and mixed-convention timestamps and accepted absent directories. Validate UTC grid, timezone convention, duplicates, missing bars, calendar months, OHLCV when supplied and incomplete latest bars. Fail on missing/empty input directories. | `core/data_coverage.py`, `scripts/coverage_report.py`, `tests/test_data_coverage.py`, `tests/test_phase2_regressions.py`. |
| C-10 | Historical coverage reproduction was a positive finding. Preserve the original report files and data. New validation may classify malformed data differently. | Historical coverage Markdown/CSV unchanged. |
| C-11 | Empty required timeframes and boolean/nonintegral minimums passed. Reject them. | `core/htf_context.py`, `tests/test_phase2_regressions.py`. |
| C-12 | Completed-candle alignment and strict validation were positive findings. Preserve behavior. | Existing HTF tests retained. |
| C-13 | Fetch guard protected only selected subdirectories. Require output outside the repository and validate output filenames. | `scripts/fetch_trend_sr_history.py`, isolation regression tests. Fetch was never run. |
| C-14 | Preserve neutral default, status reporting and point-in-time volume proxy. Share calculation with the upstream API. | `core/whale_flow.py`, proxy and tests. |
| D-02 | README mixed file counts and stale module presence. Count `tests/test_*.py` and correct the module references. | `README.md`. The current copy has 64 test files. |
| D-03, D-04 | Architecture had stale schema count and invalid timeframe casing. AST inspection of `main.DECISION_FIELDS` gives 69. Use supported `1h,4h,1d`. | `SYSTEM_ARCHITECTURE.md`. |
| D-05 | Historical wording confused targeted tests with a full suite and omitted modified README. Clarify audit status and preserve historical results. | `IMPLEMENTATION_REPORT.md`, `CLEANUP_REPORT.md`. |
| D-07 | Historical negative research and ledger evidence were positive verification findings. Preserve them without rerunning research or changing conclusions. | `reports/offline_research_2026-12-25.md` unchanged. |

## Accounting and delivery guarantees

The liquidation boundary solves entry margin less entry costs and accrued
funding plus directional price PnL equal to maintenance plus estimated exit and
liquidation fees at mark notional. The sizing cap reserves the requested buffer
and worst payable funding over the configured maximum hold plus one bar.
Intrabar liquidation takes precedence when OHLC cannot establish execution
order. Gaps fill at the bar open. This remains a simplified isolated-margin
simulation, with no exchange-specific tiers or funding settlement schedule.

The outbox serializes cooperating local workers using a stable lock file.
A durable in-flight record precedes the sender call. A timeout, interruption or
post-send persistence failure cannot safely be retried automatically. Only
`DeliveryNotSent` explicitly certifies a safe retry. An unknown outcome
requires external reconciliation. Exactly-once visible delivery requires
receiver-side idempotency. No network transport is included.

## Workspace preservation audit

The current original audit status has one modified tracked file, `README.md`,
and 25 untracked files. The review's A.2 listing matches those 25. The complete
list is recorded below.

~~~
CLEANUP_REPORT.md
IMPLEMENTATION_REPORT.md
SYSTEM_ARCHITECTURE.md
core/data_coverage.py
core/feedback_outbox.py
core/hold_diagnostics.py
core/htf_context.py
core/replay_accounting.py
core/trend_sr_whale_proxy.py
core/whale_flow.py
reports/coverage_2026-12-25.csv
reports/coverage_2026-12-25.md
reports/offline_research_2026-12-25.md
scripts/coverage_report.py
scripts/fetch_trend_sr_history.py
scripts/hold_funnel_report.py
scripts/replay_paper_exits.py
tests/test_data_coverage.py
tests/test_feedback_outbox.py
tests/test_hold_diagnostics.py
tests/test_htf_context.py
tests/test_replay_accounting.py
tests/test_replay_accounting_integration.py
tests/test_replay_paper_exits.py
tests/test_whale_flow.py
~~~

Candidate earlier list (23 files, inferred):

~~~
SYSTEM_ARCHITECTURE.md
core/data_coverage.py
core/feedback_outbox.py
core/hold_diagnostics.py
core/htf_context.py
core/replay_accounting.py
core/trend_sr_whale_proxy.py
core/whale_flow.py
reports/coverage_2026-12-25.csv
reports/coverage_2026-12-25.md
reports/offline_research_2026-12-25.md
scripts/coverage_report.py
scripts/fetch_trend_sr_history.py
scripts/hold_funnel_report.py
scripts/replay_paper_exits.py
tests/test_data_coverage.py
tests/test_feedback_outbox.py
tests/test_hold_diagnostics.py
tests/test_htf_context.py
tests/test_replay_accounting.py
tests/test_replay_accounting_integration.py
tests/test_replay_paper_exits.py
tests/test_whale_flow.py
~~~

The original 23-file snapshot was not supplied in the review artifacts. File
creation times place `IMPLEMENTATION_REPORT.md` and `CLEANUP_REPORT.md` last,
at the same recorded time. Removing those two names from the list above gives
the candidate earlier 23-file list. This is a reconstruction from timestamps,
not proof of the earlier status. The exact historical difference remains
unverified without the initial snapshot.

The review's latest-plus-audit overlay lists four fewer untracked files than
the original audit because the proxy, fetch script, replay script and replay
test are tracked in upstream main. The proxy and replay script require
reconciliation, while the fetch script and replay test originally matched.
Review scripts, outputs and test temporary files were written outside the
original audit workspace. The original status still lists 25 files. Git could
not inspect the original `.pytest_cache` directory because of permissions.
No files were deleted from the original workspace.

## Verification

Verification results and final Git status are recorded below.

### Executed checks

Python 3.14.7, pandas 3.1.0, pytest 9.2.0 on Windows.

| Command | Result |
|---|---|
| `python -m pytest tests --collect-only -q` | 636 collected, exit 0 |
| `python -m pytest --collect-only -q` | 647 collected, 23 collection errors, exit 2. Errors come from the separate day-trading test trees, as in the review. |
| `python -m pytest tests -q --basetemp=../phase2-baseline-full-temp --tb=short` in the independent baseline | 606 passed, 0 failed, 0 skipped, 0 deselected, 222 warnings, 981.29 s |
| `python -m pytest tests -q --basetemp=../phase2-final-full-temp --tb=short` in the correction copy | 636 passed, 0 failed, 0 skipped, 0 deselected, 221 warnings, 846.40 s |
| `python -m compileall -q core scripts tests` | Exit 0 |
| `git diff --check` | Exit 0. This checks tracked diffs. |
| `python main.py --help` | Exit 0 |
| `python scripts/coverage_report.py --help` | Exit 0 |
| `python scripts/hold_funnel_report.py --help` | Exit 0 |
| `python scripts/replay_paper_exits.py --help` | Exit 0 |
| `python scripts/replay_paper_exits.py replay --help` | Exit 0 |
| `python scripts/fetch_trend_sr_history.py --help` | Exit 0 |

The first full correction run was stopped after 56% when a final recovery
test was added. The 636-test run began before the recovery helper was added,
so the affected tests were rerun afterward. The final-state full run is
recorded below. Test output was redirected to the corresponding
`../phase2-*-full.txt` files. `PYTHON_DOTENV_DISABLED=1` was set for full runs.
Unique temporary directories avoided the inaccessible default pytest directory.

The final targeted command was

~~~powershell
python -m pytest tests/test_phase2_regressions.py tests/test_feedback_outbox.py tests/test_replay_accounting_integration.py tests/test_replay_accounting.py tests/test_hold_diagnostics.py tests/test_data_coverage.py tests/test_htf_context.py tests/test_whale_flow.py -q --basetemp=../phase2-target-temp-05 --tb=short
~~~

It passed 69 tests with no warnings. Earlier targeted runs exposed changed
expectations and a default temporary-directory permission error. Those
issues were corrected or the temporary path was redirected. The upstream
replay test file was retained and its 18 tests passed in the targeted and
full runs.

### Artifacts

The test runs generated ignored caches, bytecode, local test databases,
paper-session fixtures, `logs/audit.log`, `logs/bot.log`, and `state.json` in
the independent copies. Temporary pytest directories and redirected output
files are in the workspace parent. File metadata and Git status were
inspected. No original audit files were removed or rewritten.

The review folder contained `REVIEW_REPORT.md`, `repro_review.py`,
`repro_output.txt`, `replay_upstream_vs_audit.diff`, `collect_audit.txt`,
`collect_main.txt`, `full_audit.txt`, `full_main.txt`, and the four
`targeted_*.txt` outputs. They were left in place.

### Final-state full run

With `PYTHON_DOTENV_DISABLED=1` and `PYTHONUNBUFFERED=1` set, the final
correction copy ran

~~~powershell
python -m pytest tests -q --basetemp=../phase2-verified-full-temp --tb=short *> ../phase2-verified-full.txt
~~~

Result **636 passed, 0 failed, 0 skipped, 0 deselected, 221 warnings** in
776.21 s, exit 0. Warnings include existing `datetime.utcnow()` deprecations.
The independently copied audit baseline passed all 606 tests. The final
full run occurred after the recovery helper was added.

### Final Git status

The correction copy remains detached at the verified upstream SHA. Nothing
is staged or committed. Git reported a permission warning for the user-level
ignore file. The status below is the observed result.

~~~text
 M README.md
 M core/trend_sr_whale_proxy.py
 M scripts/fetch_trend_sr_history.py
 M scripts/replay_paper_exits.py
?? CLEANUP_REPORT.md
?? IMPLEMENTATION_REPORT.md
?? PHASE2_CORRECTION_REPORT.md
?? SYSTEM_ARCHITECTURE.md
?? core/data_coverage.py
?? core/feedback_outbox.py
?? core/hold_diagnostics.py
?? core/htf_context.py
?? core/replay_accounting.py
?? core/whale_flow.py
?? reports/coverage_2026-12-25.csv
?? reports/coverage_2026-12-25.md
?? reports/offline_research_2026-12-25.md
?? scripts/coverage_report.py
?? scripts/hold_funnel_report.py
?? tests/test_data_coverage.py
?? tests/test_feedback_outbox.py
?? tests/test_hold_diagnostics.py
?? tests/test_htf_context.py
?? tests/test_phase2_regressions.py
?? tests/test_replay_accounting.py
?? tests/test_replay_accounting_integration.py
?? tests/test_whale_flow.py
~~~

## Unresolved issues and verdict

The exact original 23-file snapshot remains unavailable. The two report files
identified above are a timestamp-based reconstruction. Production integration
and server state remain unverified by design. The simplified liquidation model
does not represent exchange-specific liquidation tiers. Unknown delivery
outcomes require manual reconciliation or receiver-side idempotency.

**CORRECTIONS PARTIALLY VERIFIED**

All executed crypto tests passed. The historical workspace-count discrepancy
cannot be established conclusively without the earlier status listing.
