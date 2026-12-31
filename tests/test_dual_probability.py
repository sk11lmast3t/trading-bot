"""Chronological calibration tests; fixtures are synthetic and not market evidence."""
import numpy as np
import pandas as pd
import pytest

from core.dual_probability import (
    ENGINE_FEATURES, evaluate_probability_artifact, fit_engine_probability,
    load_probability_artifact, net_expected_value, save_probability_artifact,
)


def _rows(engine, direction="LONG", *, partition="search", count=200, seed=17,
          start="2026-01-01T00:00:00Z"):
    rng = np.random.default_rng(seed)
    names = ENGINE_FEATURES[engine]
    rows = []
    first = pd.Timestamp(start)
    for i in range(count):
        features = {name: float(rng.normal()) for name in names}
        signal = features[names[0]] + 0.8 * rng.normal()
        rows.append({
            "trade_id": f"{engine}-{direction}-{partition}-{i}",
            "engine": engine, "direction": direction, "partition": partition,
            "feature_time": (first + pd.Timedelta(minutes=60 * i - 5)).isoformat(),
            "entry_time": (first + pd.Timedelta(minutes=60 * i)).isoformat(),
            "outcome_time": (first + pd.Timedelta(minutes=60 * i + 30)).isoformat(),
            "features": features, "target_first": bool(signal > 0),
        })
    return rows


@pytest.mark.parametrize("engine", list(ENGINE_FEATURES))
def test_engines_fit_independent_chronological_models(engine):
    artifact = fit_engine_probability(_rows(engine), engine=engine, direction="LONG")
    assert artifact.engine == engine
    assert artifact.direction == "LONG"
    assert artifact.training_samples == 120
    assert artifact.calibration_samples == 40
    assert artifact.search_tail_samples == 40
    assert artifact.search_start < artifact.fitted_through < artifact.evaluation_through
    probability = artifact.predict_target_first(
        {name: 0.0 for name in artifact.feature_names})
    assert 0.0 <= probability <= 1.0
    assert artifact.production_approved is False


def test_validation_only_evaluates_frozen_artifact_and_uses_training_baseline():
    engine = "liquidity_sweep_reversal"
    artifact = fit_engine_probability(_rows(engine, "SHORT"), engine=engine, direction="SHORT")
    validation = _rows(engine, "SHORT", partition="validation", seed=43)
    metrics = evaluate_probability_artifact(artifact, validation)
    assert metrics["partition"] == "validation"
    assert metrics["sample_count"] == 200
    assert metrics["base_rate_brier_score"] == pytest.approx(
        np.mean((np.array([row["target_first"] for row in validation], dtype=float)
                 - artifact.training_base_rate) ** 2))
    assert artifact.validation_evaluated is False  # evaluation never mutates the frozen model


def test_model_artifact_round_trips_without_production_approval(tmp_path):
    engine = "breakout_retest_continuation"
    artifact = fit_engine_probability(_rows(engine), engine=engine, direction="LONG")
    path = tmp_path / "models" / "breakout_long.json"
    digest = save_probability_artifact(artifact, str(path))
    loaded = load_probability_artifact(str(path))
    features = {name: 0.25 for name in loaded.feature_names}
    assert len(digest) == 64
    assert loaded.predict_target_first(features) == pytest.approx(
        artifact.predict_target_first(features))
    assert not loaded.production_approved


def test_holdout_llm_hypothesis_and_future_features_are_rejected():
    engine = "liquidity_sweep_reversal"
    rows = _rows(engine)
    with pytest.raises(ValueError, match="HOLDOUT"):
        fit_engine_probability(rows, engine=engine, direction="LONG", partition="holdout")
    with pytest.raises(ValueError, match="LLM hypotheses"):
        fit_engine_probability([{**rows[0],
                                 "analysis_kind": "observational_hypothesis_not_cause"},
                                *rows[1:]], engine=engine, direction="LONG")
    rows[0]["feature_time"] = rows[0]["entry_time"]
    rows[0]["feature_time"] = (pd.Timestamp(rows[0]["entry_time"])
                                + pd.Timedelta(minutes=1)).isoformat()
    with pytest.raises(ValueError, match="features must predate entry"):
        fit_engine_probability(rows, engine=engine, direction="LONG")


def test_models_do_not_pool_directions_or_engines():
    rows = _rows("liquidity_sweep_reversal", "LONG")
    with pytest.raises(ValueError, match="insufficient rows"):
        fit_engine_probability(rows, engine="liquidity_sweep_reversal", direction="SHORT")
    with pytest.raises(ValueError, match="insufficient rows"):
        fit_engine_probability(rows, engine="breakout_retest_continuation", direction="LONG")


def test_expected_value_requires_net_outcomes_and_valid_probabilities():
    assert net_expected_value(0.6, 2.0, 1.0) == pytest.approx(0.8)
    assert net_expected_value(0.4, 1.0, 1.0) == pytest.approx(-0.2)
    with pytest.raises(ValueError):
        net_expected_value(1.1, 2.0, 1.0)
