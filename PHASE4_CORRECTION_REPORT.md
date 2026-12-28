# Phase 4 Correction Report

## Verdict

**PHASE 4 FIXES VERIFIED.**

The four research defects were corrected in a separate workspace. The final crypto suite passed 688 tests. The separate day-trading test trees still have 23 collection errors. No production integration or deployment was performed.

## Scope and provenance

- Correction workspace — `phase4-correction-ca64aba3d0`
- Remote GitHub `main` verified with a read-only `git ls-remote origin refs/heads/main` from the upstream review checkout — `7fcac494d4776116a93b91a7d8a16ffd74801764`.
- The correction workspace is detached at that SHA with the Phase 2 changes overlaid. No commit represents the uncommitted corrections.
- [Verified source manifest](../phase4-verified-source-manifest-ca64aba3d0.json) records SHA-256 hashes for 371 tracked and nonignored untracked files before this report. Its SHA-256 is `75312b9bf1eb7dff191fb2d0aaf9b3bc32a8d84e270bd2fce8a8fb524a45fb7b`. Comparison with the snapshot taken before the final test run found only documentation changes to README and SYSTEM_ARCHITECTURE during that run. Source and test hashes were unchanged.
- Windows, Python 3.14.7, pandas 3.1.0, pytest 9.2.0. Dotenv loading was disabled. The Python test processes used a socket guard. No exchange or webhook requests were made.

## Files corrected relative to Phase 2

- `scripts/replay_paper_exits.py`
- `core/data_coverage.py`
- `core/htf_context.py`
- `core/replay_accounting.py`
- `scripts/coverage_report.py`
- `scripts/fetch_trend_sr_history.py`
- `tests/test_data_coverage.py`
- `tests/test_phase4_research_fixes.py` — new regression tests
- `README.md`
- `SYSTEM_ARCHITECTURE.md`
- `IMPLEMENTATION_REPORT.md`
- `PHASE2_CORRECTION_REPORT.md` — historical report marked as superseded for these findings
- `PHASE4_CORRECTION_REPORT.md` — this report

The historical coverage and negative research reports were preserved. `evolve/gates.py` and `evolve/splits.py` were not modified.

## 1. Stop-loss accounting

The replay used a slipped exit fill to compute gross PnL and then subtracted exit slippage again. The paper close path in `main.py` computes gross PnL from the gap-aware reference price and deducts entry fee, entry slippage, exit fee, exit slippage and funding separately.

Replay now follows that convention. For side s, entry E and reference R, gross PnL per unit is s × (R − E). Net PnL subtracts the costs once. The returned exit price remains the actual simulated fill. R uses the same net PnL divided by planned unit stop risk including configured costs.

With entry 100, taker fee 0.0005 and slippage 0.0003:

| Direction | Reference | Gross | Entry fee / slip | Exit fee / slip | Before | After |
|---|---:|---:|---:|---:|---:|---:|
| LONG stop | 98 | −2 | 0.05 / 0.03 | 0.049 / 0.0294 | −2.1878 | −2.1584 |
| SHORT stop | 102 | −2 | 0.05 / 0.03 | 0.051 / 0.0306 | −2.1922 | −2.1616 |

The regression tests also exercise gap opens at 96 and 104 and take-profit fills in both directions. Resting take-profit fills use the paper engine's explicit zero exit slippage and configured TP fee role. Entry slippage remains charged once. The replay models full position exits; the inspected paper exit path does not provide a partial-exit accounting path to reproduce.

## 2. Historical coverage and split eligibility

Timestamp-only files previously bypassed OHLCV validation. File-based eligibility now requires timestamp, open, high, low, close and volume. Missing columns return invalid history without reporting 100% coverage. Numeric, finite, positive price, nonnegative volume and OHLC relationship checks remain in place.

The frozen splitter uses calendar bounds and can include windows with internal gaps. The validator now uses `month_windows` and the same first 10 search, next 2 validation and final 2 holdout selections. Each selected window must contain every expected base-grid timestamp. Duplicates, unsorted input, non-UTC split timestamps and insufficient windows prevent eligibility. File eligibility also checks that the frozen timestamp reader can parse the file. The coverage percentage threshold remains unchanged.

Tests compare actual `discover_splits` windows against coverage results. They cover missing candles in search, validation and holdout, multiple incomplete months, fully covered windows and gaps in unused months. Gaps outside selected windows are still reported and remain subject to the existing overall threshold. A 15-month 5m series with one missing search candle is rejected despite coverage above 99.99%. A mixed-format file rejected by the frozen reader is also ineligible.

The report's status describes history quality separately from split eligibility. A complete short history can be status `ok` and still be ineligible for the 14-window frozen split.

## 3. Point-in-time causality

HTF validation previously inspected future timestamps before applying the completed-bar cutoff. It now filters to candles closed by the decision time before checking order, duplicates and UTC alignment. Future and forming rows cannot change an earlier context. Unplaceable NaT timestamps still fail closed.

Mark selection now checks duplicates and locates the latest close only within the completed historical subset. Stale, duplicate historical and invalid marks remain unavailable.

Synthetic tests compare twelve completed 5m bars at 01:00 with the same data plus future 01:01 rows and future duplicates. Context and mark remain unchanged. Historical duplicates, historical off-grid rows and NaT are rejected. Timezone normalization and stale-context checks remain covered by the existing suite.

## 4. Replay output isolation

Replay and history fetch now share canonical repository exclusion. Repository root and all descendants are rejected, including core, config, scripts, reports, paper sessions and models. Network shares, foreign drive paths on non-Windows hosts and drive-relative paths are rejected before resolution. Native absolute external paths are accepted.

Replay labels allow letters, digits, underscores and hyphens, starting with a letter or digit. Separators, traversal and absolute labels are rejected. Each generated filename is checked against the selected external directory. Existing outputs are preflighted before replay loads a model or generates results. CSV and JSON outputs use exclusive creation. History fetch checks per-symbol destinations and creates its temporary file exclusively before replacing the intended history file.

Tests cover repository paths, native temporary paths, drive-relative and UNC strings, traversal and both separator styles, symlinks into the repository, existing output files and preflight behavior. No test wrote to a repository destination. No history fetch was performed.

## Verification

All final commands ran from the correction workspace with a unique external pytest temporary directory and the offline environment described above.

| Check | Result |
|---|---|
| `python -m pytest --collect-only -q tests --basetemp=../phase4-collect-final-temp-ca64aba3d0` | 688 collected, exit 0 |
| `python -m pytest tests -q --basetemp=../phase4-complete-temp-ca64aba3d0 --tb=short` | 688 passed, 0 failed, 0 skipped, 0 deselected, 227 warnings, 730.30 s, exit 0 |
| `python -m pytest tests/test_phase4_research_fixes.py tests/test_data_coverage.py tests/test_phase2_regressions.py -q --basetemp=../phase4-target-final-temp-ca64aba3d0 --tb=short` | 86 passed, 6 warnings, exit 0 |
| `python -m pytest tests/test_data_coverage.py tests/test_phase4_research_fixes.py::test_invalid_history_cli_reports_failure -q --basetemp=../phase4-render-temp-ca64aba3d0 --tb=short` | 6 passed, exit 0 |
| `python -m compileall -q core scripts tests evolve strategies main.py` | Exit 0 |
| `git diff --check` | Exit 0 |
| Separate whitespace and conflict-marker scan of untracked files | No findings |
| CLI help for coverage, HOLD, fetch, replay, replay subcommand and main | All exit 0 |
| Repository-wide `python -m pytest --collect-only -q` | 699 collected, 23 errors, exit 2 |

The full crypto run emitted existing UTC deprecation warnings in risk/state code and pandas warnings about the exchange adapter's inplace argument. The separate day-trading trees have missing trader modules and duplicate test module names. No repository-wide success is claimed.

An earlier broader targeted run passed 138 tests. Initial fixture errors were corrected. Two superseded full runs were stopped locally after further corrections. Only the completed final run above is used for the final full-suite verdict.

Evidence is retained in [full run](../phase4-complete-ca64aba3d0.txt), [final targeted run](../phase4-target-final-ca64aba3d0.txt), [collection](../phase4-collect-final-ca64aba3d0.txt), [root collection](../phase4-root-final-ca64aba3d0.txt), [compile](../phase4-compile-final-ca64aba3d0.txt), [diff check](../phase4-diff-final-ca64aba3d0.txt) and [CLI checks](../phase4-final-cli-ca64aba3d0.txt).

## Remaining limitations

The replay still uses simplified isolated liquidation, bar-level fills, prorated funding and conservative liquidation priority. Exchange-specific maintenance tiers, contract sizing, mark prices, settlement schedules and execution behavior require separate validation. No exchange behavior or profitability was verified.

The frozen splitter itself still checks calendar bounds. Consumers must honor the coverage eligibility result before using a dataset. The validator does not alter or repair data. Its frozen timestamp reader is used read-only.

Path checks protect normal local filesystem use and exclusive creation prevents overwriting existing replay outputs. They do not guarantee protection against a hostile process changing directory links during execution. Symlink tests passed in this environment.

Feedback delivery behavior and live safeguards were unchanged. No production state, production server, tmux process, exchange or webhook was accessed. No leverage, trading mode or live safety setting was changed.

## Git status

The correction workspace has four modified tracked files and 25 untracked files including this report. Nothing is staged. The modified tracked files are `README.md`, `core/trend_sr_whale_proxy.py`, `scripts/fetch_trend_sr_history.py` and `scripts/replay_paper_exits.py`.

The untracked files include the inherited Phase 2 documentation, reports and research modules, plus the new Phase 4 test and this report. The original audit and Phase 2 workspaces were preserved. No reset, clean, commit, push, merge or deployment was performed.


### Final status output

~~~text
 M README.md
 M core/trend_sr_whale_proxy.py
 M scripts/fetch_trend_sr_history.py
 M scripts/replay_paper_exits.py
?? CLEANUP_REPORT.md
?? IMPLEMENTATION_REPORT.md
?? PHASE2_CORRECTION_REPORT.md
?? PHASE4_CORRECTION_REPORT.md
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
?? tests/test_phase4_research_fixes.py
?? tests/test_replay_accounting.py
?? tests/test_replay_accounting_integration.py
?? tests/test_whale_flow.py
~~~

### Additional command details

The earlier broader targeted run used the following command before the final frozen-reader compatibility check. The final targeted and full runs above include that check.

~~~powershell
python -m pytest tests/test_phase4_research_fixes.py tests/test_phase2_regressions.py tests/test_feedback_outbox.py tests/test_replay_accounting_integration.py tests/test_replay_accounting.py tests/test_hold_diagnostics.py tests/test_data_coverage.py tests/test_htf_context.py tests/test_whale_flow.py tests/test_replay_paper_exits.py -q --basetemp=../phase4-target-temp2-ca64aba3d0 --tb=short
python -m pytest --collect-only -q --basetemp=../phase4-root-final-temp-ca64aba3d0 --tb=short
python scripts/coverage_report.py --help
python scripts/hold_funnel_report.py --help
python scripts/fetch_trend_sr_history.py --help
python scripts/replay_paper_exits.py --help
python scripts/replay_paper_exits.py replay --help
python main.py --help
~~~
