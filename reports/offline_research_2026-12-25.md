# Offline Research & Negative-Results Report — 2026-12-25

Scope: reproducible offline diagnostics run from a clean audit worktree based on
`origin/main` commit `5c9e2f8` (`feat/server-audit-safety-hardening`). No
production server, live model, production state, decision journal, outbox,
ledger, historical report, or trained model was modified or executed. No
backtests, evolution cycles, or Hermes runs were performed.

**Nothing in this report is evidence of a trading edge or profitability.**
Negative and inconclusive results are preserved deliberately.

## 1. Environment and data snapshot

- Python 3.14.7, pandas 3.1.0, numpy 2.4.2, pytest 9.2.0 (Windows audit host).
- Tracked local data (`data_kucoin/`): 9 symbols × 5-minute KuCoin CSVs:
  BNB/USDT, BTC/USDT, ETH/USDT, NEAR/USDT, SOL/USDT, TRX/USDT, UNI/USDT,
  XRP/USDT, ZEC/USDT.
- Each covered CSV spans 2025-08-12 to 2026-11-12 with 100.00% timestamp
  coverage and 14 fully covered UTC calendar months (split-eligible under the
  frozen `evolve/splits.py` calendar rules).
- `catalogs/` is not tracked at this HEAD; GRU assets are under `models/`.
- Production-server data and state cannot be inspected from this Windows
  workspace; server-reported facts below are labelled **server-reported
  (unverified)**.

## 2. Reproducible offline coverage diagnostic

Command (writes only new files; refuses to overwrite):

```powershell
python scripts/coverage_report.py --data data_kucoin `
  --expect-symbols RIVER/USDT EDEN/USDT JELLYJELLY/USDT POWER/USDT GRAM/USDT USELESS/USDT `
  --out reports/coverage_2026-12-25.md --csv reports/coverage_2026-12-25.csv
```

Result on 2026-12-25: **15 entries — ok=9, thin=0, missing=6**.

- `ok`: the 9 tracked symbols above (all split-eligible, 0 missing bars, 0 gaps).
- `thin`: 0 locally.
- `missing_data`: RIVER/USDT, EDEN/USDT, JELLYJELLY/USDT, POWER/USDT,
  GRAM/USDT, USELESS/USDT — **not present in local data; no OHLCV fabricated**.
- Server-reported thin-history gaps for these symbols are consistent with local
  absence but remain **server-reported (unverified)**; obtaining data requires
  exchange/server access.

## 3. Frozen evolution evidence (read-only)

Source: `evolve/ledger.jsonl` (21 lines, append-only, untouched; latest
`evolve_0021`, recorded 2026-12-04) and `reports/evolve_2026-12-04.md`.
Frozen guardrails `evolve/gates.py` and `evolve/splits.py` were read only.

- All 21 candidates have verdict `failed`; **0 passed**; no
  `config/paper_candidates.json` exists.
- `evolve_0021` (search and validation only; no holdout):
  - Search: 741 trades, net **−42.12 bps/trade**, Bonferroni-adjusted CI
    **[-72.02, -8.78]** bps, 0/9 profitable symbols, 3/10 positive months.
  - Validation: **121 trades** (gate requires 300+), net **+4.06 bps/trade**,
    adjusted CI **[-77.72, +91.74]** (crosses zero), positive in **1/2**
    validation months (gate requires majority), fails 1.5× cost stress
    (net −8.49 bps/trade).
  - Gate failure reasons recorded: insufficient validation trades,
    Bonferroni CI lower bound not above zero, no majority positive months,
    validation expectancy not positive at 1.5× costs, search expectancy not
    positive.

## 4. Preserved negative results — server-reported (unverified)

The following figures were reported by the production/server audit context and
are preserved verbatim. They were **not** re-run or independently verified in
this workspace; the trained model and production replay inputs are not present
locally and running backtests is out of scope for this audit.

| Variant | Trades | Net PnL | Mean R | Win rate | Status |
|---|---:|---:|---:|---:|---|
| Control | 25 | −$0.85 | −0.159R | 40% | server-reported (unverified) |
| Volume-shock | 24 | −$1.05 | −0.244R | 37.5% | server-reported (unverified) |
| Random baseline | n/a | mean −$0.22 | mean −0.24R | n/a | server-reported (unverified) |

Interpretation: reported whale/volume-shock and random variants were negative;
no positive edge has been demonstrated. The clean `core/whale_flow.py` interface
keeps the default provider neutral and marks unavailable whale data as
`unavailable`/`requires_access` rather than fabricating signals.

## 5. Preserved local research artifact — `trend_sr_report.txt`

A local copy of `trend_sr_report.txt` (Downloads, 2026-12-08, outside the git
worktree) records a search-partition-only `trend_sr_prob` research run.
It was read only and is **not** regenerated here (no backtests run).

Key preserved negative/inconclusive findings:

- 65,448 search bars; 2,195 setups passed geometry and R:R after costs.
- Out-of-sample: 1,343 setups, expectancy **−0.8 bps** per setup, median
  −128.9 bps, win 31.6%, t = −0.09 (no edge).
- Probability buckets: p ≥ 0.55 (n=6) mean **−41.0 bps**, win 16.7%;
  p ≥ 0.45 (n=34) mean +39.8 bps with t=+0.95 (not significant).
- Portfolio simulation: 23 trades, net +$0.70 on $100 (+0.70%), max closed-trade
  drawdown 1.84%, t=+0.66 on per-trade bps — explicitly **not evidence of an
  edge**.
- Runner exits underperformed fixed target on the same 10 eligible entries:
  mean **−0.50R** vs **−0.48R**, 1/10 improved.
- Whale/wallet flow: **NOT tested** (neutral stub; no historical data).
- 5m coverage gap in that report's own universe: 9 symbols only (no thin coins).

## 6. Diagnostic tooling reproduced by tests (not backtests)

Targeted offline checks (see `IMPLEMENTATION_REPORT.md` for exact commands and
counts) validate:

- `core/htf_context.py`: strict 1H/4H/1D completed-candle context from 5m bars,
  UTC alignment, reject stale/incomplete.
- `core/whale_flow.py` + alias `core/trend_sr_whale_proxy.py`: provider status
  interface and offline volume-shock proxy; neutral default; coverage facts.
- `core/data_coverage.py` + `scripts/coverage_report.py`: thin-coin reporting.
- `core/replay_accounting.py` + opt-in flags in `scripts/replay_paper_exits.py`:
  liquidation, funding, unrealized equity/margin/exposure; legacy defaults
  unchanged.
- `core/hold_diagnostics.py` + `scripts/hold_funnel_report.py`: read-only
  HOLD/skip funnel diagnostics from `logs/decisions.csv` (no production log is
  present locally; tests use synthetic fixtures).
- `core/feedback_outbox.py`: append-only event journal with durable event IDs,
  per-event delivery state, failed-event retention, exact message preservation,
  and legacy outbox migration (offline only; no webhook requests).

## 7. Not reproducible locally / requires access

- Production paper session state (`data/paper_sessions/paper_trendsr_ee3_50.state.json`
  server-reported path), production `logs/decisions.csv`, live model
  `models/trend_sr_prob_model.json`, server reports, thin-coin server data, and
  production model metrics: **REQUIRES ACCESS** / **UNKNOWN**, untouched.
- Hermes / messaging runtime and production feedback delivery state:
  **UNKNOWN / REQUIRES ACCESS**; no network calls or webhook tests sent.
- Server-side `scripts/research_trend_sr_tf.py` and paper reports: preserved
  untouched on server (server-reported untracked files); not present in this
  worktree, not fabricated.
