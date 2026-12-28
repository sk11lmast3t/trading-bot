"""Bound, synthetic candidate evidence for isolated Evolve CLI tests."""
import hashlib

import evolve.evaluate as evaluate
import evolve.__main__ as cli


def seed_bound_candidate(tmp_path, monkeypatch, params=None):
    directory = tmp_path / "candidates"
    directory.mkdir()
    source = "class Candidate(BaseStrategy):\n    def analyze(self, df):\n        return TradeSetup(Signal.HOLD)\n"
    (directory / "trial.py").write_text(source, encoding="utf-8")
    monkeypatch.setattr(evaluate, "CANDIDATE_DIR", str(directory))
    monkeypatch.setattr(evaluate, "validated_history_fingerprint",
                        lambda _data_dir: "test-data")
    costs = {"maker_fee": .0002, "taker_fee": .0005, "slippage": .0003}
    monkeypatch.setattr(cli, "load_costs", lambda *args: costs)
    metrics = {"trades": 400, "adjusted_ci": [1, 2], "months": 2,
               "profitable_months": 2, "symbols": 2, "profitable_symbols": 2,
               "net_bps_per_trade": 1, "median_stop_pct": 2, "median_target_pct": 5,
               "trade_geometry": [(2, 5, 1)]}
    result = {"base": metrics, "stress": {"net_bps_per_trade": 1}}
    candidate_params = {"stop_pct": .02, "min_target_pct": .05,
                        "max_leverage": 1.0, "hold_minutes": 30.0,
                        "data_dir": "test-data",
                        **(params or {})}
    identity_context = cli._candidate_identity_context(candidate_params)
    binding = {
        "code_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "data_sha256": "test-data",
        "evaluation_sha256": evaluate.evaluation_identity_hash(
            costs, candidate_params["hold_minutes"], 1.5, False, identity_context),
    }
    cli.append_entry({"event": "candidate", "name": "trial", "verdict": "passed",
                      **cli._settings(), "binding": binding, "search": result,
                      "params": candidate_params})
    return result
