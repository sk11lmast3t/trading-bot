import pytest
import json

import numpy as np


def test_legacy_coinlobster_environment_does_not_attach_a_provider(monkeypatch):
    from config.settings import BotConfig
    import core.strategies as strategies
    import core.trend_sr_live as trend_live

    received = []

    class StrategyStub:
        def __init__(self, config):
            received.append(config)

    monkeypatch.setattr(trend_live, "TrendSrProbStrategy", StrategyStub)
    monkeypatch.setenv("COINLOBSTER_ENABLED", "true")
    monkeypatch.setenv("COINLOBSTER_SOURCE", "public")
    cfg = BotConfig()
    cfg.mode = "paper"
    cfg.strategy.active_strategy = "trend_sr_prob"

    result = strategies.get_strategy(cfg)
    assert isinstance(result, StrategyStub)
    assert received == [cfg]
    assert not hasattr(cfg.strategy, "coinlobster_enabled")


def test_replay_cli_no_longer_accepts_whale_inputs():
    from scripts.replay_paper_exits import parser

    with pytest.raises(SystemExit):
        parser().parse_args(["train", "--whale", "volume_shock"])


def test_legacy_model_feature_name_loads_as_a_neutral_compatibility_slot(tmp_path):
    import core.trend_sr_live as trend_live
    from core.trend_sr_prob import LogisticModel

    model = LogisticModel().fit(np.array([[0.0] * 16, [1.0] * 16]),
                                np.array([0.0, 1.0]), min_samples=2)
    path = tmp_path / "legacy-model.json"
    trend_live.save_model(model, str(path), {"feature_version": "legacy"})
    payload = json.loads(path.read_text())
    payload["features"][-1] = "whale"
    payload["meta"]["model_sha256"] = trend_live._model_digest(payload)
    path.write_text(json.dumps(payload))

    loaded = trend_live.load_model(str(path))
    assert loaded.fitted
    assert trend_live.FEATURES[-1] == "reserved_neutral"
