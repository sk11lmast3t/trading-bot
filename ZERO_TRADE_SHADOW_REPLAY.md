TREND/S-R/PROBABILITY RESEARCH BACKTEST (search partition only; validation and holdout not loaded)
NOTE: The `trend_blocked_side` counter below came from an earlier diagnostic implementation and is inflated. Do not interpret it as directional trend-filter rejections. Candidate/outcome replay uses the existing default filter; corrected detailed rejection counts were not regenerated for this artifact.
Symbols: BTC/USDT, ETH/USDT, SOL/USDT
Search months: 2025-09 .. 2026-06; test months start at index 4
Costs: fee 0.001 per side, slippage 0.0003 (round trip 0.26%), spot-style, 1x
Parameters were fixed in advance and NOT tuned on these results.

SIGNAL FUNNEL (all search months, before the model)
  bars: 21816
  invalid_indicator: 0
  bad_range: 0
  missing_completed_5m_event: 0
  insufficient_daily_context: 0
  no_reaction_candle: 304
  trend_blocked_side: 21512
  regime_identified: 21816
  reaction: 21512
  zone_detected: 21512
  zone_candidate: 5946
  trigger_confirmed: 1754
  trigger_missing: 4192
  stop_valid: 1297
  no_zone: 4911
  no_clustered_zone: 0
  zone_not_retested: 4911
  stop_too_tight: 450
  stop_too_wide: 7
  blocked_by_opposing_zone: 1139
  poor_net_rr: 11
  opposing_zone_clear: 158
  net_rr_pass: 147
  gap_beyond_levels: 0
  no_entry_bar: 0
  candidate_setup: 147
  setups that passed geometry and R:R (training/test pool): 145

WALK-FORWARD MODEL FITS (month, train samples, fitted?, train hit rate, test setups)
  2026-01: train=55 fitted=False base_rate=0.273 test_setups=0
  2026-02: train=71 fitted=False base_rate=0.282 test_setups=0
  2026-03: train=89 fitted=False base_rate=0.303 test_setups=0
  2026-04: train=101 fitted=False base_rate=0.287 test_setups=0
  2026-05: train=110 fitted=False base_rate=0.273 test_setups=0
  2026-06: train=125 fitted=False base_rate=0.288 test_setups=0

No test samples.

This is a research backtest on the search partition. It is not evidence of an edge.
