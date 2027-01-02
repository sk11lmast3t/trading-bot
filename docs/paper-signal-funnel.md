# Paper Signal Funnel

`main.py` writes one CSV decision row after a symbol's completed-candle
evaluation. The `signal_funnel_json` cell contains an ordered array of stage
events. Data-fetch failures are recorded as failed data stages. The existing
decision status and `primary_rejection_reason` retain the final blocking
reason.

Each event contains an ISO-8601 timestamp, symbol, strategy ID, engine ID,
optional setup ID and direction, stage name, `passed` (`true`, `false`, or
`null`), reason, and JSON-safe numeric/context values. `null` means the stage
was not reached; it must not be counted as a rejection. Every row is completed
with explicit downstream `not_evaluated:upstream_stage` events.

## Stages

| Stage | Evidence recorded |
|---|---|
| `evaluation_started` | Mode and requested interval |
| `market_data_present`, `fresh_market_data`, `sufficient_candle_history` | Candle presence, freshness, and available/required counts |
| `hourly_evaluation_boundary` | Completed 5m bar close and boundary decision |
| `higher_timeframe_context` | Validation result and completed 1h/4h/1d bar counts |
| `market_regime_identified`, `trend_filter` | 1h/4h regime counts, daily 3-close macro direction, and LONG/SHORT directional reactions rejected by that daily filter |
| `liquidity_clustering`, `zone_validity`, `liquidity_zone_detected` | Raw clusters, clusters rejected by minimum touches, valid zones, retest candidates, and generator rejection counters |
| `sweep_reclaim_confirmation`, `breakout_confirmation` | Volume-qualified, still-held sweep/reclaim and breakout trigger evidence, recorded separately even though the old strategy treats them as alternatives |
| `entry_confirmation` | Confirmed or missing 5m sweep/reclaim or breakout trigger |
| `stop_geometry`, `opposing_zone_clearance` | Stop-width result and whether a nearby opposing zone blocks the target |
| `setup_expiry` | The current trend/S-R setup is not queued; it is eligible only for an immediate quote check in the same evaluation |
| `candidate_setup_detected` | Candidate direction, trigger, stop fraction, target R, and net R:R |
| `probability_calculated`, `probability_threshold` | Raw model output, event semantics, calibration status, and applicable threshold |
| `expected_value_calculation` | Expected R, net R:R, and conditional non-target R when evaluated |
| `minimum_reward_risk` | Strategy net-R:R gate and its configured minimum |
| `strategy_signal`, `executable_quote` | Directional strategy output and executable quote/geometry check |
| `gru_filter`, `risk_governor`, `existing_symbol_position`, `maximum_open_positions` | Existing downstream filters and context |
| `position_sizing`, `trend_sr_sizing_plan` | Sizing decision, probability, expected value, notional, margin, risk and leverage |
| `leverage_liquidation_safety` | Requested leverage, planned stop distance, modeled liquidation distance, and rejection reason |
| `stop_risk_budget`, `portfolio_position_cap`, `portfolio_exposure_and_heat` | Portfolio-level risk and exposure gates |
| `minimum_exchange_order`, `order_submitted`, `order_filled` | Paper exchange market-minimum validation, order outcome, and fill quantity/price |

Some stages are strategy-specific. A stage that has no applicable implementation
is marked not evaluated; the report does not claim the check passed.

## Reading probability values

Only a `probability_calculated` event with a finite value contributes to
probability summary statistics. The `signal_confidence` column on a HOLD row is
not a model probability. For `trend_sr_prob`, the event semantics identify the
model target-first event. A fitted logistic output is still a research estimate
until independently evaluated for chronological out-of-sample calibration.
SEARCH target-first frequency is not individual future prediction accuracy.

The strategy gate uses `Params.p_min` for aligned setups and `Params.p_counter`
for counter-trend setups, followed by positive expected value. When
`--trend-sr-sizing` is enabled, its separate sizing gate requires the configured
65% floor; it maps 65% to 15x and 70% to 20x before stop/liquidation caps. These
are separate gates and the telemetry records each separately.

Expected R is computed as:

```text
P(target-first) * net reward in R
  + (1 - P(target-first)) * conditional non-target mean R
```

The net reward in R includes the configured round-trip fee/slippage estimate.
The non-target mean comes from the model's training metadata and is not a
guaranteed loss value. Funding and actual exchange fills are separate execution
assumptions; this formula does not establish calibrated probability or
profitability.

`generate_samples(..., allow_countertrend=True)` exists only for the offline
trend-filter comparison. It is rejected when `live_decision=True`; live
`trend_sr_prob` calls retain the existing daily filter.

## Evaluation timing and limits

`trend_sr_prob` consumes completed 5m candles and validates completed higher
timeframes. Its wrapper accepts a decision only when the newest completed 5m
bar ends on an hour boundary, the data is no more than ten minutes stale, and
at least 6,000 5m rows are available. It then uses strict completed 1h/4h/1d
context (minimum 500/125/3 bars). An hourly setup is checked against the current
top-of-book reference immediately; it is not queued for a later bar or held
valid until a separate expiry time. The quote check is not a guaranteed fill.

In paper mode, `PaperExchange` loads public CCXT market metadata and checks
available market minimum amount/cost, contract-size conversion, configured
notional/margin/exposure caps, and simulated fill behavior. This is not an
actual order or a guarantee that live KuCoin precision, leverage tiers,
maintenance margin, mark-price liquidation, funding settlement, or order
acceptance will match. No exchange-specific rejection can occur in a replay
that never reaches the paper exchange.

## Command

```bash
python -B scripts/signal_funnel_report.py --decisions logs/decisions.csv
```

The reporter is read-only. It includes stage pass/fail/not-evaluated counts,
primary strategy reasons in older CSVs without `signal_funnel_json`, probability
summaries grouped by symbol, engine, and direction, and rejection counts grouped
by symbol, direction, strategy, engine, setup ID, stage, and reason. Unknown
context stays labeled unknown; it is not inferred. Older HOLD confidence values
are intentionally excluded. For a session-specific view, select the correct
CSV file; `logs/decisions.csv` does not include a paper session ID by default.

## Regression coverage

`tests/test_signal_funnel.py` tests serialization, explicit not-evaluated
stages, probability grouping, and exclusion of HOLD confidence. The
`trend_sr_live` tests verify boundary, setup-generation, probability, and
expected-value telemetry without changing decision results. These synthetic
fixtures validate code behavior only; they are not market evidence.

## Trend-filter comparison

Run `python -B scripts/research_trend_filter_validation.py --data data_kucoin`
to fit on frozen SEARCH samples and compare the unchanged daily filter with an
offline countertrend-bypass candidate on VALIDATION. The script never loads
HOLDOUT OHLCV outcomes and does not select or deploy a new policy. A validation
comparison is not an independent holdout result or production approval.
