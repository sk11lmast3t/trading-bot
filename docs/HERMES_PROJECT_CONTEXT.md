# Hermes project context — paper research

## Purpose
This repository is an existing cryptocurrency bot with offline research, paper simulation, risk controls, and optional read-only analytics. Hermes is an explanatory and review assistant, not a trading executor.

## Strategy workflows
- The default strategy remains controlled by config/settings.py; do not switch it implicitly.
- trend_sr_prob is a separate paper-only strategy whose saved model belongs to an older completed-hour decision definition. Do not reuse that model for different entry timing or call its output validated for a new strategy.
- mtf_30m_trend_15m_setup_5m_entry is an explicit paper-only deterministic rule: completed 30m trend -> completed 15m pullback/recovery -> completed 5m EMA reclaim. Its 0.70 score is not a probability. Sizing stays under existing portfolio, stop-risk, margin and exposure limits.
- CoinLobster is optional read-only radar analytics. It is not individual trade execution or wallet attribution. Whale activity on small Solana assets needs a separate verified source and is not part of this strategy.
- Evolve is separate from Hermes chat and is only invoked explicitly. Its local proposer can use the Qwen 2B Ollama model through the loopback-only native API configuration in the ignored evolve/.llm_env file. Candidate source still passes the existing import, worker, coverage, chronological split and promotion gates. Evolve does not retrain calibrated probabilities from paper trades automatically and does not modify the running bot.

## Review workflow
1. Inspect Git branch, HEAD, staged/unstaged diffs, and untracked files before changes.
2. Preserve existing model artifacts and user files. Never read or print secrets.
3. Make one scoped paper-only change with focused regression tests.
4. Run focused tests, then configured suite, compileall, CLI checks and git diff --check.
5. Review the entire diff and documentation against code.
6. Do not automatically launch Evolve cycles or start a paper process. Do not commit/push/merge/deploy without direct user request for that action. Never access production or enable live orders.

## Safety boundaries
Do not read .env, shell histories, credential stores, private keys, authenticated config, or Hermes auth material. Do not invoke exchange order methods. Do not change live-trading safeguards. Do not claim model calibration, profitability, whale identity, or successful connectivity without evidence. If a request asks to trade, execute orders, or weaken protections, stop and ask for a separate explicit review.
