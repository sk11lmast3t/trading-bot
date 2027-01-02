# Zero Trade / HOLD Diagnostic Report

**Review scope:** local-only diagnostics for the active paper session. No trading thresholds, sizing, leverage, order code, or running VPS files were changed. No order was placed.

**Local review worktree:** `C:\Users\webdeveloper\Downloads\rea-main\zero-trade-diagnostics-20270101`, branch `codex/zero-trade-diagnostics-20270101`, base HEAD `9548a90ccbe4079863bbb6c081780f86f997b3f1`.

## Live run identity

Read-only inspection of the active VPS process and its worktree confirmed:

- **Session:** `probA100_optionA_20270101_043537_retry`
- **Source checkout / revision:** `/home/ubuntu/trading-bot-paper-optionA-9548a90`, `9548a90ccbe4079863bbb6c081780f86f997b3f1`
- **Process:** `main.py --mode paper --exchange kucoinfutures --strategy trend_sr_prob --timeframe 5m --symbols BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT --capital 100 --trend-sr-sizing ...`
- **Loaded implementation:** `core.trend_sr_live.TrendSrProbStrategy`; feature version `completed-context-entry-v2`.
- **Engine:** the `trend_sr_prob` strategy, with its one-hour support/resistance setup generator. Sweep/reclaim and breakout are trigger alternatives inside that generator, not two independent engines.
- **Mode and safeguards:** paper only; real order execution disabled. `--trend-sr-sizing` is enabled. Requested leverage is probability-based 15x–20x for qualifying setups, subject to stop/liquidation caps. No position means the displayed current leverage remains 1x.
- **Portfolio:** $100 starting paper equity; sizing profile’s configured margin allocation cap is 40% of equity. No position or order existed in the inspected state.
- **Symbols:** BTC, ETH, SOL USDT-margined futures.

## Live decision-log evidence

At the latest read-only VPS check, `logs/decisions.csv` had **589 rows**, ending at `2027-01-01T20:45:00`. All 589 were `skipped:hold`.

| Diagnostic metric | Observed result |
|---|---:|
| Total recorded symbol evaluations | 589 |
| Valid data evaluations | Not recoverable from this older CSV schema; no per-stage data counters were recorded |
| Candidate setups detected | 0 |
| Probability-qualified setups | 0; no candidate reached probability calculation |
| Positive-EV setups | 0; EV was not evaluated |
| Risk-qualified setups | 0; sizing/risk stages were not reached |
| Execution-qualified setups | 0; exchange minimum/order stages were not reached |
| Rejected by probability | 0; no probability values existed in these rows |
| Rejected by EV | 0; no EV values existed in these rows |
| Rejected by stop/liquidation | 0; these gates were not reached |
| Rejected by minimum order | 0; exchange minimum was not reached |
| Other rejection reasons | 541 `not_hour_boundary`; 48 `no_setup` |
| Actual submitted orders | 0 |
| Actual fills | 0 |

The current run’s `signal_funnel_json` field is absent, so old rows cannot be reconstructed into detailed generator stage counters. The 48 `no_setup` rows are the **first proven strategy bottleneck**: the strategy ran its hourly setup check but generated no candidate. The deployed log does not say whether each failed on regime, zone, retest, trigger, stop geometry, opposing-zone clearance, or minimum R:R. Those subreasons cannot be honestly inferred after the fact.

The 541 `not_hour_boundary` records are expected skips between scheduled hourly decision points, not rejected candidate trades. The 589 rows are symbol decision records, not the process’s 5-second polling-cycle count.

### Probability and EV findings

The live probability distribution is **N/A (0 observations)** by symbol, engine, and direction. There is no evidence that the 65% gate rejected a live opportunity; no setup reached that gate. `signal_confidence` on HOLD rows is not a probability.

The strategy’s internal `Params` use a 0.45 floor for aligned candidates and 0.65 for counter-trend candidates. The separately enabled `trend_sr_sizing` plan imposes its own 0.65 minimum, with its requested leverage mapping from 15x at 0.65 to 20x at 0.70, before per-trade stop/liquidation caps. Both gates are downstream of candidate generation.

The model artifact’s reported SEARCH target-first rate of about **0.2957** is a historical training/base rate, not the live model’s probability output and not demonstrated future accuracy. Expected R is `p * net_reward_R + (1-p) * conditional_non_target_mean_R`; the terms are R multiples. Strategy research costs are 0.10% fee plus 0.03% slippage per side (0.26% round trip). The active checkout’s runtime defaults are 0.06% taker fee and 0.05% slippage per side (0.22% round trip), with funding set to 0 and a 30-minute configured maximum hold. Runtime risk sizing passes these configured costs through the risk manager. These research and runtime cost assumptions are not identical, and the non-target outcome is a training estimate. This is a model/cost-basis limitation, not evidence that EV rejected the current run.

## Schedule, data causality, and execution path

The reviewed strategy intentionally consumes completed 5-minute bars and only evaluates a setup when the newest completed 5-minute bar closes exactly on an hour. It requires 6,000 5-minute rows, fresh data, and completed 1h/4h/1d context with 500/125/3 bars. This limits decision opportunities to hourly boundaries. A setup must include its 5-minute sweep/reclaim or breakout trigger in the current decision window; it is not queued for later. An immediate top-of-book reference check follows a candidate. This can miss setups between hourly checks, but there is no evidence that changing cadence is safe or warranted.

Code-level review and the focused HTF tests support completed-bar synchronization and causal feature construction. The old VPS CSV has no HTF timestamps or row counts, so the historical live session cannot independently prove every data timestamp.

No exchange, minimum-order, margin, or fill rejection can explain this zero-trade period: the run stopped at setup generation first. Paper code uses public CCXT market metadata when available and a simplified internal liquidation estimate; it does not establish live KuCoin order or liquidation equivalence.

## KuCoin contract evidence

One unauthenticated read-only request to KuCoin’s public active-contract endpoint returned HTTP 200. Observed metadata at review time:

| Contract | Multiplier | Lot | Tick | Max leverage (API) | Maintenance margin field | Risk step | Taker fee field |
|---|---:|---:|---:|---:|---:|---:|---:|
| XBTUSDTM | 0.001 | 1 | 0.1 | 125x | 0.004 | 125,000 | 0.0006 |
| ETHUSDTM | 0.01 | 1 | 0.01 | 100x | 0.005 | 250,000 | 0.0006 |
| SOLUSDTM | 0.1 | 1 | 0.001 | 75x | 0.007 | 150,000 | 0.0006 |

This public response provides live contract facts, but the active paper sizing and liquidation model uses a generic configured 1% maintenance assumption and an internal approximation; it is not tier-by-tier KuCoin liquidation math. Public `maxLeverage` is not proof of the user account’s eligible leverage or risk tier. KuCoin documents the contract metadata fields in [Get All Symbols](https://www.kucoin.com/docs-new/api-3470220) and [Get Symbol](https://www.kucoin.com/docs-new/api-3470221); contract risk and liquidation terms can depend on current tier and mark price ([KuCoin Futures terms](https://www.kucoin.com/support/47497300094068)).

## Shadow historical replay

Ran the existing research script without changing parameters and without loading validation or holdout data:

```text
python -B scripts/research_trend_sr_prob.py --data data_kucoin --symbols BTC/USDT ETH/USDT SOL/USDT --first-test-month 4 --out ZERO_TRADE_SHADOW_REPLAY.md
```

The SEARCH-only generator counted 21,816 eligible bars, 21,512 regimes/zones, 5,946 zone candidates, 1,754 confirmed triggers, 1,297 valid stops, 158 opposing-zone-clear cases, 147 net-R:R passes, and 145 fully resolved samples. The walk-forward model did **not** fit in any requested test month: prior resolved training counts ranged from 55 to 125, below the configured 150 minimum. Therefore there were no chronological test predictions, calibration metrics, or out-of-sample trade results. This replay demonstrates that the fixed setup rules can generate historical candidates in SEARCH; it does not establish profitability, live signal frequency, probability calibration, or exchange execution.

The replay artifact is [ZERO_TRADE_SHADOW_REPLAY.md](ZERO_TRADE_SHADOW_REPLAY.md). It uses only SEARCH; it is not a tuning result.

## Local diagnostic changes

An isolated worktree at `C:\Users\webdeveloper\Downloads\rea-main\zero-trade-diagnostics-20270101` adds an ordered JSON signal funnel to each decision row, including stage-level pass/fail/not-evaluated status, reason, event time, symbol, strategy/engine/setup IDs, direction, and relevant values. The strategy generator now exposes existing internal rejection counts for future paper runs. A read-only summary command groups actual model outputs by symbol, engine, and side and excludes HOLD confidence. Thresholds and trade decisions remain unchanged.

The instrumentation uses explicit pass/fail/not-evaluated stage records. It records regime, clustering and zone validity, daily directional filtering, sweep/reclaim and breakout evidence, stop geometry, opposing-zone clearance, immediate-only expiry, and downstream probability/risk/execution stages. Added research counters do not change live candidate eligibility. Trigger scanning continues to select the same newest qualifying trigger; scanning the remainder of that one-hour window only supplies separate trigger counts. The experimental countertrend bypass is restricted to offline research and is rejected when `live_decision=True`.

Files modified:

- `README.md`
- `SYSTEM_ARCHITECTURE.md`
- `core/trend_sr_live.py`
- `core/trend_sr_prob.py`
- `evolve/propose.py` (post-session local follow-up: 300-second proposal HTTP timeout)
- `core/strategies.py` (preserves compatibility with default-model test doubles while passing explicit non-default model paths)
- `main.py`
- `tests/test_trend_sr_live.py`
- `tests/test_evolve_propose.py` (timeout regression)

Files added:

- `core/signal_funnel.py`
- `docs/paper-signal-funnel.md`
- `scripts/research_trend_filter_validation.py`
- `scripts/signal_funnel_report.py`
- `tests/test_signal_funnel.py`
- `ZERO_TRADE_SHADOW_REPLAY.md`
- `ZERO_TRADE_SHADOW_REPLAY_ALL9.md` (preserved earlier run; its old trend-rejection counter was inflated and should not be used)
- `TREND_FILTER_VALIDATION_ALL9.md`
- `ZERO_TRADE_DIAGNOSTIC_REPORT.md`

No local changes were pushed or deployed. The running VPS session remains on its original revision and was only read.

## Frozen trend-filter comparison

The offline comparison loaded SEARCH and VALIDATION partitions for the nine locally covered symbols. It did not load or evaluate HOLDOUT outcomes. The current-filter variant had 443 resolved SEARCH training samples and 55 resolved VALIDATION candidates. Its validation fixed-outcome mean was +11.6 bps, median −99.8 bps, and target-first fraction 0.382. Its four unchanged probability+EV gate accepts had a +255.5 bps mean, but n=4 is far too small to infer an edge. The SEARCH-fitted model's validation Brier was 0.2272 compared with 0.2434 for the constant SEARCH base-rate predictor; one small validation window does not establish calibrated probabilities.

The research-only countertrend bypass raised the sets to 624 SEARCH training and 84 VALIDATION candidates, but the all-candidate validation mean was −20.2 bps, median −113.8 bps, target-first fraction 0.298. Its unchanged probability+EV gates accepted one sample, which is not meaningful evidence. Its Brier was 0.2041 versus its 0.2091 constant-base-rate baseline. These results do not justify removing or weakening the daily trend filter. They also do not test separately specified reversal and continuation policies. Full output is [TREND_FILTER_VALIDATION_ALL9.md](TREND_FILTER_VALIDATION_ALL9.md).

Both preserved SEARCH shadow replay artifacts have the same caveat: their old `trend_blocked_side` diagnostic counter was inflated because it counted an opposing direction even without a directional reaction. Their sample outcomes are historical research output; do not use that counter as rejection evidence. A fresh all-nine replay was started but stopped before completion to prioritize final full-suite verification, so no corrected full-replay counters are claimed.

## Dual-engine status

The repository already contains distinct paper-only `liquidity_sweep_reversal` and `breakout_retest_continuation` strategy classes and registry IDs. Their setup logic is separate: sweep/reversal requires a zone sweep/reclaim and reversal confirmation, while breakout/continuation requires an accepted breakout, retest, and continuation confirmation. Each has separate structural entry/stop/target setup generation. Both currently emit a fixed 0.50 ranking score, not a probability, and have no qualified engine-specific performance evidence. `core/dual_probability.py` is offline research code only and has no qualified trade rows to fit; it is not connected to runtime sizing. Shared portfolio/order management remains shared application infrastructure. This diagnostics work does not migrate the running strategy or authorize either engine for a new run.

## Verification

Final focused regression command:

```text
python -B -m pytest -q -p no:cacheprovider --tb=short --basetemp=C:\Users\webdeveloper\AppData\Local\Temp\pytest-zero-trade-audit-focused3-20270102 tests/test_signal_funnel.py tests/test_trend_sr_live.py tests/test_trend_sr_prob.py
```

Result: **24 passed in 48.54s**.

Final full root suite command:

```text
python -B -m pytest -q -p no:cacheprovider --tb=short --basetemp=C:\Users\webdeveloper\AppData\Local\Temp\pytest-zero-trade-audit-final2-20270102 .
```

Result before the later Evolve HTTP-timeout follow-up: **1464 passed in 749.95s (12:29)**. Root discovery completed with zero collection errors. The full run includes the configured test trees; it is the root aggregate, not a separately timed result for each tree.

Additional checks:

- `python -B -m compileall -q core evolve scripts tests day_trading day-trader-tests main.py` — passed.
- `git diff --check` — passed after all source, documentation, and report edits.
- `python -B scripts/research_trend_filter_validation.py --help` and `python -B scripts/signal_funnel_report.py --help` — passed.
- Research replay above — completed; no test-month model fit, for the stated minimum-sample reason.

**Conclusion:** zero trades are currently explained by zero generated candidates at the only recorded hourly setup checks, not by probability, EV, leverage, risk, exchange minimum, or fill rejection. The deeper cause among setup-generation subconditions remains unobserved in the old VPS log. The local telemetry changes are ready for review but are not active on the VPS.

## Follow-up: local Ollama Evolve timeout

After the paper session, the VPS Evolve ledger showed `evolve_0024` with `code_hash: null` and `TimeoutError: timed out`; Search and Validation were empty. A direct local Ollama prompt returned after **90.351 seconds**, matching the prior 90-second HTTP timeout. The local Evolve proposal HTTP timeout was raised to 300 seconds and a regression assertion was added. `python -B -m pytest -q -p no:cacheprovider --tb=short --basetemp=C:\Users\webdeveloper\AppData\Local\Temp\pytest-llm-timeout-20270102 tests/test_evolve_propose.py` passed **21 tests in 5.85s**. The full 1,464-test suite was not rerun after this narrow follow-up. A post-change `compileall` attempt failed because the OS reported insufficient disk space; AST syntax parsing passed, and `git diff --check` passed. This change exists only in the local worktree; the VPS still has the 90-second timeout until the change is reviewed and deployed to the paper checkout. Do not rerun Evolve there against the old source expecting this fix.
