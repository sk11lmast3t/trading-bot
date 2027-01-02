# Probabilistic Forecast and Decision Architecture

## Scope and status

This design applies the forecasting/decision separation described in the supplied study notes. The notes are not the complete original book, so this document makes no claim to reproduce unavailable proofs or exercises.

This is a research design, not a production or paper-execution change. No forecast or optimizer described here is approved for runtime sizing. The current production safeguards and strategy selection remain unchanged.

## Repository audit at base revision `88a20f9803027798419ee62d69d54ec3b0df1518` plus the current uncommitted Phase 2 work

| Concern | Existing implementation | Gap before probabilistic decisions |
|---|---|---|
| Current old paper strategy | `core/trend_sr_live.py` wraps `core/trend_sr_prob.py`; the previously inspected VPS run used this strategy. | The old run recorded 589 decisions (541 hourly-boundary skips, 48 `no_setup`) and no candidates. The old rows have no funnel JSON, so their deeper setup-stage causes cannot be reconstructed. |
| Sweep engine | `LiquiditySweepReversalStrategy` in `core/liquidity_engines.py`, paper-only, separate 15m sweep/reclaim and 5m reversal setup logic. | Setup confidence is a fixed 0.50 ranking score. No qualified per-engine realized outcome dataset or validation evidence. |
| Breakout engine | `BreakoutRetestContinuationStrategy` in `core/liquidity_engines.py`, paper-only, separate accepted-breakout/retest and 5m continuation setup logic. | Same fixed ranking score and absence of qualified per-engine realized outcome evidence. |
| Binary probability research | `core/dual_probability.py` accepts engine/direction-specific chronological rows, fits a logistic model and Platt calibrator on SEARCH, and evaluates frozen VALIDATION. It rejects HOLDOUT and LLM hypotheses. `scripts/build_dual_engine_outcomes.py` creates one-partition historical simulation rows with independent engine/side identity, pre-entry feature snapshots and itemized outcomes. | A one-week BTC VALIDATION smoke replay produced zero candidate rows. Full SEARCH and VALIDATION datasets have not been generated or audited. Rows are OHLCV simulations, not observed exchange fills. The current probability model predicts target-first, not the complete net-return distribution. |
| Decision and risk | `core/strategy_engine.py`, `core/risk_manager.py`, `core/trend_sr_sizing.py`, shared fills and portfolio checks. | Current risk gates do not consume a verified dual-engine predictive distribution and documented utility optimizer. |
| Outcome storage | `core/state.py` stores closed trade accounting and strategy identity; `main.py` writes trade journal and review snapshots. The historical dataset producer stores engine-specific features, regime and complete replay cost rows. | Runtime paper journal integration with frozen forecast artifact identity is not implemented. Do not infer forecast features later from an LLM review. |
| Data splits | `evolve/splits.py` and `core/research_data.py` provide chronological SEARCH/VALIDATION/HOLDOUT boundaries. | Split enforcement must be applied to generated engine outcomes and any pre-entry feature snapshots; HOLDOUT stays unavailable until the full design is frozen. |
| Funnel diagnostics | `core/signal_funnel.py` and `scripts/signal_funnel_report.py` are in the pushed diagnostics branch. | Real paper observations require that branch to be merged and deployed to a separate paper checkout, then a fresh session. Synthetic tests do not prove live-candidate stage telemetry. |

## Forecast contract

Forecast and decision are separate immutable records. Forecasting must not choose leverage or issue orders.

### Forecast identity

Each forecast record must contain:

- Unique `forecast_id`, `setup_id`, and, once filled, `trade_id`.
- `engine_id` exactly `liquidity_sweep_reversal` or `breakout_retest_continuation`.
- `direction` LONG or SHORT; symbol; regime; completed-bar `feature_time`; intended decision and entry times.
- Feature schema/version, values, and source-data identity/hash.
- Model artifact ID/hash and training/calibration window identity.
- Probabilities for target-first, stop-first, expiry, and net-profitable outcomes, with uncertainty and sample support.
- Conditional net-R distribution summary and distribution artifact/version, including its fee, slippage, funding, exit and fill assumptions.

Rows with post-entry features, unknown engine identity, duplicate IDs, unresolved outcomes, inconsistent costs, or incomplete accounting are rejected from formal evaluation. Features must be timestamped no later than the decision/entry event they describe. Closed-trade outcome time must be later than entry.

Keep four independent forecast populations: sweep LONG, sweep SHORT, breakout LONG, and breakout SHORT. Regime slices are reported within each population. No pooling across engines or sides to pass a minimum-evidence gate. If hierarchical sharing is later proposed, it requires a separate frozen experiment and must not replace those independent reports.

## Outcome target and accounting

The canonical continuous outcome is realized net R and net return from complete trade accounting, not a proxy made from target/stop touches alone. A separate target-first label is useful, but must not be called net profitability. Partial exits, trailing stops, time exits, gap fills, funding, fees, slippage and liquidation can make those labels differ.

For each closed trade, preserve gross PnL, entry/exit fees, entry/exit slippage, funding, other explicit costs, net PnL, initial risk in account currency, net R, net return, exit reason, fill model, and all partial-exit legs. Reconcile the sum of legs and costs to account balance/equity before admitting the outcome row. Missing costs are unknown, not zero, unless the source records the configured zero explicitly.

Use the same cost and fill assumptions in fitting, validation and decision EV. Do not add entry or exit costs twice if they are already embedded in realized net PnL.

## Binary Bayesian estimate

For target-first only, a transparent Beta-Binomial summary is allowed:

`p | D ~ Beta(alpha + successes, beta + non_target_first)`

The prior is an explicit modeling assumption, not evidence. Report sensitivity to at least a uniform prior and Jeffreys prior. Any other prior needs a documented external or strictly SEARCH-derived justification. Give posterior mean and interval plus the raw successes/non-target counts. A prior must not make a thin engine/side/regime cell appear deployment-ready.

The posterior of a binary target-first event is not the predictive distribution of continuous net R. Keep them separately named and evaluated.

## Net-return distribution

Begin with empirical conditional net-R outcomes for each engine and side, and report sample count, mean, median, quantiles, variance, skew, tail losses and uncertainty. Where a bootstrap is used, resample time blocks or independent evaluation episodes rather than treating adjacent trades as independent. Compare candidate parametric fits against the empirical distribution; do not assume normal returns by default. Use model uncertainty and finite-sample intervals in decision simulation. Sparse cells return `insufficient_evidence`, never a fabricated distribution or fallback probability from another engine.

Distribution quality reports should include chronological prediction-interval coverage, interval width/sharpness, quantile calibration, and PIT only for a continuous predictive CDF whose construction makes PIT meaningful. Show interval uncertainty and sample size. A single small validation window cannot establish calibration.

## Chronological forecast verification

1. Freeze feature, outcome and cost schemas before model fitting.
2. Build SEARCH rows separately for each engine and side. Fit model parameters and any prior only on SEARCH.
3. Use a chronological SEARCH tail for calibration/model selection with overlapping outcome horizons purged at partition boundaries.
4. Freeze model, features, costs, decision policy and artifact hashes before opening VALIDATION.
5. On VALIDATION, compare binary Brier/log loss with a constant base-rate predictor fitted from SEARCH. Report calibration bins with uncertainty and raw denominators; report continuous distribution coverage, quantile calibration, PIT where applicable, sharpness and tail diagnostics.
6. Assess decisions on the same frozen validation design with a predeclared multiple-outcome net-EV calculation. Do not select a policy and then report its selection sample as independent evidence.
7. Preserve HOLDOUT untouched until the complete architecture and policy are frozen. Run it once under the existing holdout rules.

No fixed trade count alone is proof of adequacy. Define sufficient evidence from uncertainty and decision consequences. If the relevant side/engine/regime interval is too wide to distinguish the decision from skip, abstain and report insufficient evidence.

## Deterministic decision layer

The decision layer consumes a frozen forecast and a user-visible preference policy. It alone may select skip/trade, target/stop alternative, margin and leverage. The language model is excluded from this path.

For multiple mutually exclusive exit outcomes, compute:

`EV_net_R = sum(p_i * conditional_net_R_i)`

The two-outcome shortcut `p*G - (1-p)*L` is used only when those two outcomes fully represent the actual exit process. Probability of target-first is not substituted for probability of net-profit without evidence that the events coincide.

Evaluate risk-neutral expected net PnL with explicit downside/liquidation/portfolio constraints as a transparent baseline. Any risk-adjusted utility alternative requires a documented configurable preference and sensitivity report; no hidden coefficient. Skip is always a feasible action. A higher forecast mean alone does not justify larger size when uncertainty or tail risk is large.

For every feasible `(margin, leverage, exit policy)` candidate, simulate account PnL from the forecast distribution with the same fee, slippage, funding, gap, partial-exit and fill assumptions. Reject candidates violating verified venue leverage/contract tiers, margin, stop-risk, liquidation buffer, minimum order, portfolio exposure, or aggregate downside constraints. Margin and leverage remain separate variables, with `notional = margin * leverage` only when the venue's contract convention supports that approximation.

The stop-risk cap `notional <= budget / (stop_distance + round_trip_cost + gap_allowance)` is a constraint, not a standalone optimal allocation. No raw-probability-to-leverage map is authorized.

## Portfolio dependence

Estimate covariance only from aligned, same-horizon observations and preserve symbol/engine/direction attribution. Report raw sample windows and missingness. Compare a robust/shrinkage estimator with simple empirical estimates. If covariance is unstable or coverage is inadequate, do not claim diversification; apply configured aggregate exposure limits and abstain from covariance-based allocation.

Portfolio simulation must include concurrent BTC/ETH/SOL positions and correlated signals across both engines. Independent engine models do not imply independent returns.

## Phased execution gates

| Phase | Work | Completion proof / stop condition |
|---|---|---|
| 1 | Deploy existing funnel telemetry to a separate paper checkout and observe it. | Real decision rows show setup-generation pass/fail/not-evaluated reasons by symbol, direction, engine/setup where available. Until the diagnostics PR is merged and a fresh separate paper session runs, Phase 1 is implemented locally but observation is BLOCKED. |
| 2 | Create separate engine/side outcome datasets from completed-bar replay and/or paper journals with full exit accounting. | A historical replay producer is implemented locally and synthetic integration/math tests pass. One bounded BTC VALIDATION smoke replay returned zero rows. Phase 2 is not complete until SEARCH and VALIDATION files are generated and audited for counts, unique IDs, no-lookahead, engine identity, cost reconciliation and all four engine/side populations. Missing cells stay explicitly empty. |
| 3 | Fit Bayesian binary summaries and conditional net-return distributions. | SEARCH-only artifacts, explicit prior sensitivity, predictive uncertainty, schema/data hashes, and no cross-engine pooling. |
| 4 | Verify calibration and distributions chronologically. | Frozen VALIDATION Brier against SEARCH base rate; uncertainty-aware reliability results; distribution coverage/quantile/PIT and sharpness where applicable; side/engine sample counts. No evidence means no forecast deployment. |
| 5 | Implement and evaluate EV/utility decision policy offline. | Frozen costs, all outcomes represented, policy compared with skip and current policy on VALIDATION; no holdout tuning. |
| 6 | Implement a paper-only margin/leverage optimizer behind existing safety gates. | Scenario tests for uncertainty and tail loss; venue contract/liquidation evidence; sizing monotonicity and fail-closed tests. It remains disconnected from live execution. |
| 7 | Add aggregate portfolio/covariance research. | Aligned return panels, stability/missingness reports, correlated multi-position stress tests, and safe behavior when covariance is unavailable. |
| 8 | Separate paper deployment. | Explicit configuration and separate state/database/session; real paper telemetry and fills audited against the frozen research artifact. No live activation. |

## Current decision

The current evidence supports completing the telemetry PR merge and observing a separate paper run before claiming Phase 1. A local Phase 2 historical outcome producer is now under test; it must generate and pass audited partition outputs before it can feed any model. No probability-based sizing should be connected until the subsequent validation evidence passes. Phase 8 is gated on the prior evidence and a reviewed deployment diff. The old `trend_sr_prob` run does not supply dual-engine training evidence.
