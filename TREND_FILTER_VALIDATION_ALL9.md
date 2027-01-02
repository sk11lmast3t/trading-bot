# Frozen trend-filter validation comparison

Symbols: BNB/USDT, BTC/USDT, ETH/USDT, NEAR/USDT, SOL/USDT, TRX/USDT, UNI/USDT, XRP/USDT, ZEC/USDT
SEARCH: 2025-09-01 00:00:00 to 2026-07-01 00:00:00; VALIDATION: 2026-07-01 00:00:00 to 2026-09-01 00:00:00
HOLDOUT outcomes were not loaded or evaluated.
The countertrend bypass is an offline-only experiment. No production threshold or risk setting is changed.

## Current daily trend filter

SEARCH resolved training samples: 443
SEARCH direction counts: {'LONG': 184, 'SHORT': 259}
VALIDATION generated/resolved samples: 55
VALIDATION fixed-outcome all-candidate result: n=55 mean=+11.6bps median=-99.8bps target_first=0.382

SEARCH base rate: 0.2957
Conditional non-target mean R (SEARCH): -0.9586
VALIDATION Brier: 0.2272; constant SEARCH base-rate Brier: 0.2434
VALIDATION p min/median/mean/max: 0.0651 / 0.2802 / 0.2815 / 0.5126

VALIDATION unchanged probability+EV gates accepted: 4
Accepted fixed outcomes: n=4 mean=+255.5bps median=+273.3bps target_first=1.000
  accepted LONG: n=3 mean=+246.7bps median=+264.7bps target_first=1.000
  accepted SHORT: n=1 mean=+281.9bps median=+281.9bps target_first=1.000
  accepted sweep: n=0
  accepted breakout: n=4 mean=+255.5bps median=+273.3bps target_first=1.000

Probability here is an uncalibrated logistic estimate unless its validation Brier improves on the SEARCH base-rate baseline; even that single-window comparison is not production approval.

## Research-only countertrend bypass

SEARCH resolved training samples: 624
SEARCH direction counts: {'LONG': 273, 'SHORT': 351}
VALIDATION generated/resolved samples: 84
VALIDATION fixed-outcome all-candidate result: n=84 mean=-20.2bps median=-113.8bps target_first=0.298

SEARCH base rate: 0.2885
Conditional non-target mean R (SEARCH): -0.9427
VALIDATION Brier: 0.2041; constant SEARCH base-rate Brier: 0.2091
VALIDATION p min/median/mean/max: 0.0940 / 0.2926 / 0.2834 / 0.5182

VALIDATION unchanged probability+EV gates accepted: 1
Accepted fixed outcomes: n=1 mean=+120.0bps median=+120.0bps target_first=1.000
  accepted LONG: n=1 mean=+120.0bps median=+120.0bps target_first=1.000
  accepted SHORT: n=0
  accepted sweep: n=0
  accepted breakout: n=1 mean=+120.0bps median=+120.0bps target_first=1.000

Probability here is an uncalibrated logistic estimate unless its validation Brier improves on the SEARCH base-rate baseline; even that single-window comparison is not production approval.\n