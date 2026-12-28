# Cleanup Report — Audit Workspace Hygiene (2026-12-25)

## 1. Isolation and untouched production

- Audit work performed in an isolated git worktree:
  `C:\Users\webdeveloper\trading-bot-audit-dev` on branch
  `feat/server-audit-safety-hardening`, based on `origin/main` `5c9e2f8`
  (full SHA `5c9e2f8cd6851771de2d19e79a8f6ed85d7e13e7`).
- No commits, pushes, merges, resets, branch switches, fetches, deployments, or
  production changes were performed. All audit work remains uncommitted/untracked
  in the worktree for owner review.
- Production server `/home/ubuntu/trading-bot` (server-reported branch `main`,
  HEAD `5c9e2f8`) was not accessed or touched.
- Local `unified-crypto-scalper` checkout (`e2e67ab`, dirty restructure) and
  `C:\Users\webdeveloper\trading-bot-clean` (`feat/replay-paper-exits`,
  `6d06bd9`) were left untouched; replay/fetch scripts and tests were copied
  only into the audit worktree.
- Server-side `fut3` paper run was out of scope and untouched.
- Separate day-trading project (`day_trading/`, `day-trader-tests/`,
  `.claude/skills/`) was untouched.
- No tmux session, service, process, or production file was killed, restarted,
  or modified.

## 2. Secrets and sensitive data

- `.env`, `evolve/.llm_env`, `~/agents-lab/state/webhook.env`, webhook auth
  URLs, exchange credentials, and LLM keys were not read, printed, copied, or
  committed.
- Local external copies in `C:\Users\webdeveloper\Downloads`
  (`feedback_loop.py`, `feedback_loop (1).py`, `trade_feeder.py`,
  `research_trend_sr_tf.py`, `trend_sr_report.txt`) were inspected read-only
  with URLs/credential patterns redacted and left in place untouched.
- No real webhook test requests or network calls were made; the new feedback
  outbox helper uses injected local callables only.
- Previously shared webhook auth material should be treated as exposed; no
  attempt was made to use or rotate it.

## 3. Preserved production/server artifacts

Per the audit constraints, these server-reported untracked files were never
accessed, overwritten, or deleted:

- `models/trend_sr_prob_model.json` (do not replace)
- `paper_report_20261221_080429.txt`
- `paper_report_20261221_201856.txt`
- `paper_report_20261222_200228.txt`
- `paper_report_20261222_200514.txt`
- `scripts/research_trend_sr_tf.py`

Production runtime state/journal/outbox (server-reported, not local):

- `data/paper_sessions/paper_trendsr_ee3_50.state.json`
- `logs/decisions.csv`
- `trade_feedback_outbox.jsonl` (feedback state directory server-reported)
- `trade_feedback_outbox.jsonl` / learning files under
  `~/agents-lab/state/feedback` (server-reported path; unverified)

Frozen repository guardrails and history preserved without edits:

- `evolve/gates.py` — not modified
- `evolve/splits.py` — not modified
- `evolve/ledger.jsonl` — append-only; 21 lines; not rewritten or trimmed
- `reports/` historical reports and `reports_smoke/` — not modified
- `data_kucoin/`, `data_smoke/`, `models/` tracked datasets/models — not modified
- `config/settings.py` and `config/measured_costs.json` — not modified

## 4. Pre-existing repository clutter (observed, not removed)

At branch HEAD `5c9e2f8`, the following tracked root-level scratch/legacy files
exist. They predate this audit, are part of tracked history, and could belong to
owner workflows; they were deliberately **not deleted or moved** because
cleanup of tracked history requires owner review:

- `apply_all.py`, `rewrite.py`, `r2.py`, `test_trace.py`
- `audit_full_run.txt`, `audit_test_out.txt`, `audit_test_out2.txt`
- `backtest_report.superseded.md`, `backtest_results.txt`,
  `test_exits_result.txt`, `err_test.txt`
- `share2.txt`, `share3.txt`
- `scratchpad/` directory

Also note `README.md` (pre-audit) described paths such as `catalogs/`, `runs/`,
`shelves/`, and `archive/` that are not tracked at this HEAD; the audit README
update adds a clarifying snapshot note rather than deleting/moving paths or
files.

## 5. Audit additions (clean, isolated, additive)

New files created by this audit only:

- Root docs: `SYSTEM_ARCHITECTURE.md`, `IMPLEMENTATION_REPORT.md`,
  `CLEANUP_REPORT.md` (plus additive `README.md` update).
- New `core/` modules: `htf_context.py`, `whale_flow.py`,
  `trend_sr_whale_proxy.py`, `data_coverage.py`, `replay_accounting.py`,
  `hold_diagnostics.py`, `feedback_outbox.py`.
- New `scripts/`: `coverage_report.py`, `hold_funnel_report.py`,
  `replay_paper_exits.py`, `fetch_trend_sr_history.py`.
- New `tests/`: `test_htf_context.py`, `test_whale_flow.py`,
  `test_data_coverage.py`, `test_replay_accounting.py`,
  `test_replay_accounting_integration.py`, `test_hold_diagnostics.py`,
  `test_feedback_outbox.py`, `test_replay_paper_exits.py`.
- New reports: `reports/coverage_2026-12-25.md`,
  `reports/coverage_2026-12-25.csv`,
  `reports/offline_research_2026-12-25.md`.

Write-safety behavior:
- Report generators (`coverage_report.py`, `hold_funnel_report.py`,
  `replay_paper_exits.py`, `migrate_legacy_outbox`, research scripts) refuse to
  overwrite existing output files.
- Generated report files were new; no existing report was overwritten.
- Pytest temporary files were redirected to
  `C:\Users\webdeveloper\AppData\Local\Temp\opencode\pytest-audit` to avoid the
  Windows default-temp cleanup permission issue; no test artifacts were added to
  tracked paths.
- `git status --short` before writing final docs showed only intended additive
  untracked files before the README update. The final audit status included a modified README.md.

## 6. Residual risks / owner actions

1. **Remote divergence:** local `origin/main` ref remains `5c9e2f8`; remote
   `main` reports `7fcac494d4776116a93b91a7d8a16ffd74801764`. Not synced; owner
   should review before any deployment/cleanup.
2. **Server state unknown:** server files, services, feedback runtime, Hermes,
   and untracked artifacts were not verified directly; back them up before any
   cleanup or migration.
3. **Uncommitted work:** review and commit the audit files deliberately; do not
   auto-deploy or auto-replace models.
4. **Legacy feedback outbox migration:** if adopting `core/feedback_outbox.py`
   server-side, keep the legacy outbox intact, migrate to a new journal file
   (imported events marked `legacy_unknown`), and avoid duplicate sends.
5. **Root scratch files:** only remove/archive them after owner confirmation,
   since they are tracked in HEAD and may be referenced by history.
6. **Thin-coin datasets:** fetch missing symbols only through approved
   exchange/server processes and record provenance; never fabricate candles.
