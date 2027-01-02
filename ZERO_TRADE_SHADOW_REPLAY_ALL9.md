TREND/S-R/PROBABILITY RESEARCH BACKTEST (search partition only; validation and holdout not loaded)
NOTE: The `trend_blocked_side` counter below came from an earlier diagnostic implementation and is inflated. Do not interpret it as directional trend-filter rejections. Candidate/outcome replay uses the existing default filter; corrected detailed rejection counts were not regenerated for this artifact.
Symbols: BNB/USDT, BTC/USDT, ETH/USDT, NEAR/USDT, SOL/USDT, TRX/USDT, UNI/USDT, XRP/USDT, ZEC/USDT
Search months: 2025-09 .. 2026-06; test months start at index 4
Costs: fee 0.001 per side, slippage 0.0003 (round trip 0.26%), spot-style, 1x
Parameters were fixed in advance and NOT tuned on these results.

SIGNAL FUNNEL (all search months, before the model)
  bars: 65448
  invalid_indicator: 0
  bad_range: 0
  missing_completed_5m_event: 0
  insufficient_daily_context: 0
  no_reaction_candle: 2655
  trend_blocked_side: 62757
  regime_identified: 65448
  reaction: 62793
  zone_detected: 62793
  zone_candidate: 17422
  trigger_confirmed: 5023
  trigger_missing: 12399
  stop_valid: 3663
  no_zone: 14174
  no_clustered_zone: 0
  zone_not_retested: 14174
  stop_too_tight: 1202
  stop_too_wide: 158
  blocked_by_opposing_zone: 3167
  poor_net_rr: 43
  opposing_zone_clear: 496
  net_rr_pass: 453
  gap_beyond_levels: 0
  no_entry_bar: 0
  candidate_setup: 453
  setups that passed geometry and R:R (training/test pool): 443

WALK-FORWARD MODEL FITS (month, train samples, fitted?, train hit rate, test setups)
  2026-01: train=177 fitted=True base_rate=0.271 test_setups=48
  2026-02: train=223 fitted=True base_rate=0.309 test_setups=48
  2026-03: train=273 fitted=True base_rate=0.315 test_setups=47
  2026-04: train=320 fitted=True base_rate=0.297 test_setups=26
  2026-05: train=346 fitted=True base_rate=0.286 test_setups=51
  2026-06: train=397 fitted=True base_rate=0.282 test_setups=46

OUT-OF-SAMPLE SETUPS: 266
  expectancy per setup (fixed target, equal weight, ignores p):
    all setups      n=266 mean=-4.7bps median=-122.3bps win=32.3% t=-0.27
    p >= 0.45     n=28 mean=-41.1bps median=-108.5bps win=21.4% t=-1.29
    p >= 0.55     n=8 mean=-20.7bps median=-92.5bps win=25.0% t=-0.37
    p >= 0.65     n=4 mean=-39.9bps median=-97.3bps win=25.0% t=-0.61
    EV > 0          n=83 mean=-39.7bps median=-125.9bps win=25.3% t=-1.42

PROBABILITY CALIBRATION (out-of-sample; p vs actual target-hit rate)
  Brier model=0.2392 vs train-base-rate=0.2179 (lower is better); overall hit rate=0.312, mean p=0.290
  p in [0.05,0.17] n= 54 mean p=0.117 hit rate=0.278
  p in [0.17,0.26] n= 54 mean p=0.213 hit rate=0.370
  p in [0.26,0.32] n= 54 mean p=0.289 hit rate=0.370
  p in [0.32,0.39] n= 53 mean p=0.353 hit rate=0.321
  p in [0.39,0.76] n= 54 mean p=0.481 hit rate=0.204

PORTFOLIO SIMULATION ($100, 1x, caps: risk<=1%/trade, 40% notional/position, 50% total, 3 open, 3% daily-loss and 10% drawdown breakers)
  [fixed]
    trades=28 wins=6 losses=22 win rate=21.4%
    avg win=$0.611 avg loss=$-0.355
    net PnL=$-4.14 on $100 (-4.14%), end equity=$95.86, max drawdown (closed trades)=4.99%
    per-trade net return on notional: n=28 mean=-41.1bps median=-108.5bps win=21.4% t=-1.29
    skipped by portfolio rules: {'p_below_min': 238}
    halted by drawdown breaker: False
    risk fraction per trade: min=0.0027 max=0.0100 (hard cap 0.01); notional max=$39.9; corr(p, risk)=+1.00
    long: 9 trades, net $-1.15
    short: 19 trades, net $-2.98
    trend-aligned: 15 trades, net $-0.89
    range: 13 trades, net $-3.24
  [hybrid]
    trades=28 wins=7 losses=21 win rate=25.0%
    avg win=$0.593 avg loss=$-0.359
    net PnL=$-3.39 on $100 (-3.39%), end equity=$96.61, max drawdown (closed trades)=4.25%
    per-trade net return on notional: n=28 mean=-31.3bps median=-108.5bps win=25.0% t=-0.93
    skipped by portfolio rules: {'p_below_min': 238}
    halted by drawdown breaker: False
    risk fraction per trade: min=0.0027 max=0.0100 (hard cap 0.01); notional max=$39.9; corr(p, risk)=+1.00
    long: 9 trades, net $-0.78
    short: 19 trades, net $-2.60
    trend-aligned: 15 trades, net $-0.14
    range: 13 trades, net $-3.25

RUNNERS (trades eligible for partial TP + trailing: trend-aligned, strength>=0.5, persistence>=12h)
  runner-eligible trades taken: 3
  same entries, fixed target:   mean -0.22R, best +1.35R, sum -0.65R
  same entries, runner exits:   mean +0.56R, best +2.38R, sum +1.68R
  trades where the runner beat the fixed target: 2/3; runner trades above +2R: 1

This is a research backtest on the search partition. It is not evidence of an edge.
