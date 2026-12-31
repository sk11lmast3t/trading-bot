"""Chronological, engine- and direction-specific target-first calibration.

This module is an offline research API. It never supplies a probability to the
execution loop. Models are fitted from explicit SEARCH rows only; validation
is read by a separate evaluator after an artifact has been frozen. HOLDOUT is
refused here to keep it out of candidate fitting and routine evaluation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
import tempfile
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

ENGINE_FEATURES = {
    "liquidity_sweep_reversal": (
        "trend_alignment", "zone_importance", "sweep_depth_atr",
        "reclaim_bars", "structure_shift_atr", "relative_volume",
        "atr_pct", "target_distance_atr", "stop_distance_atr",
        "spread_bps", "estimated_cost_bps",
    ),
    "breakout_retest_continuation": (
        "trend_alignment", "zone_importance", "breakout_body_fraction",
        "breakout_distance_atr", "relative_volume", "retest_depth_atr",
        "time_to_retest_bars", "structure_shift_atr", "atr_pct",
        "target_distance_atr", "stop_distance_atr", "spread_bps",
        "estimated_cost_bps",
    ),
}
SUPPORTED_PARTITIONS = {"search", "validation"}


@dataclass(frozen=True)
class ProbabilityArtifact:
    engine: str
    direction: str
    feature_names: tuple[str, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    platt_coefficient: float
    platt_intercept: float
    training_samples: int
    training_base_rate: float
    calibration_samples: int
    search_tail_samples: int
    search_tail_brier: float
    search_tail_log_loss: float
    search_tail_base_rate_brier: float
    search_tail_base_rate_log_loss: float
    search_start: str
    fitted_through: str
    evaluation_through: str
    training_data_sha256: str
    model_version: str = "dual-target-first-logistic-v1"
    validation_evaluated: bool = False
    validation_metrics: dict | None = None
    production_approved: bool = False

    def raw_logit(self, features: Mapping[str, float]) -> float:
        vector = _feature_vector(features, self.feature_names)
        normalized = (vector - np.asarray(self.mean)) / np.asarray(self.scale)
        return float(np.dot(normalized, np.asarray(self.coefficients)) + self.intercept)

    def predict_target_first(self, features: Mapping[str, float]) -> float:
        """Return the research estimate. Callers must not treat this as approved sizing."""
        score = self.platt_coefficient * self.raw_logit(features) + self.platt_intercept
        return float(_sigmoid(score))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping) -> "ProbabilityArtifact":
        data = dict(value)
        data["feature_names"] = tuple(data["feature_names"])
        for key in ("mean", "scale", "coefficients"):
            data[key] = tuple(float(x) for x in data[key])
        return cls(**data)


def _sigmoid(value):
    value = np.clip(np.asarray(value, dtype=float), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-value))


def _utc(value, name):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError(f"{name} must be a valid timestamp")
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp


def _feature_vector(features, feature_names):
    if not isinstance(features, Mapping):
        raise ValueError("features must be a mapping")
    values = []
    for name in feature_names:
        try:
            value = float(features[name])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"missing or invalid feature: {name}") from exc
        if not math.isfinite(value):
            raise ValueError(f"non-finite feature: {name}")
        values.append(value)
    return np.asarray(values, dtype=float)


def _clean_rows(rows: Iterable[Mapping], engine: str, direction: str,
                feature_names: tuple[str, ...], partition: str):
    if partition not in SUPPORTED_PARTITIONS:
        raise ValueError("probability fitting/evaluation refuses HOLDOUT or unknown partitions")
    clean = []
    ids = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("each probability row must be a mapping")
        if row.get("partition") != partition:
            raise ValueError("row partition does not match the requested partition")
        if row.get("engine") != engine or row.get("direction") != direction:
            continue
        if row.get("analysis_kind") == "observational_hypothesis_not_cause":
            raise ValueError("LLM hypotheses cannot be used as probability labels")
        trade_id = row.get("trade_id")
        if not isinstance(trade_id, str) or not trade_id or trade_id in ids:
            raise ValueError("probability rows require unique non-empty trade_id values")
        ids.add(trade_id)
        entry_time = _utc(row.get("entry_time"), "entry_time")
        feature_time = _utc(row.get("feature_time"), "feature_time")
        outcome_time = _utc(row.get("outcome_time"), "outcome_time")
        if feature_time > entry_time or outcome_time <= entry_time:
            raise ValueError("features must predate entry and outcome must follow entry")
        label = row.get("target_first")
        if not isinstance(label, (bool, np.bool_, int, np.integer)) or int(label) not in (0, 1):
            raise ValueError("target_first must be a boolean or binary integer")
        clean.append((entry_time, feature_time, outcome_time, trade_id,
                      _feature_vector(row.get("features"), feature_names), int(label)))
    clean.sort(key=lambda row: (row[0], row[1]))
    return clean


def fit_engine_probability(rows: Iterable[Mapping], *, engine: str, direction: str,
                           partition: str = "search",
                           min_training_samples: int = 60,
                           min_calibration_samples: int = 30,
                           min_tail_samples: int = 30) -> ProbabilityArtifact:
    """Fit L2 logistic and Platt calibration on ordered SEARCH rows only.

    The final chronological SEARCH tail is reserved for reporting and does not
    train either component. Reported search-tail metrics are research evidence,
    not validation/holdout evidence or a production approval.
    """
    if engine not in ENGINE_FEATURES or direction not in {"LONG", "SHORT"}:
        raise ValueError("unsupported engine or direction")
    feature_names = ENGINE_FEATURES[engine]
    clean = _clean_rows(rows, engine, direction, feature_names, partition)
    required = int(min_training_samples) + int(min_calibration_samples) + int(min_tail_samples)
    if min(min_training_samples, min_calibration_samples, min_tail_samples) < 10:
        raise ValueError("each chronological partition must contain at least 10 rows")
    if len(clean) < required:
        raise ValueError(f"insufficient rows: need at least {required}, found {len(clean)}")
    train_end = int(len(clean) * 0.60)
    cal_end = int(len(clean) * 0.80)
    train, calibration, tail = clean[:train_end], clean[train_end:cal_end], clean[cal_end:]
    # Purge labels that mature after the next partition begins. This is needed
    # when different symbols have overlapping positions/holding periods.
    train = [row for row in train if row[2] < calibration[0][0]]
    calibration = [row for row in calibration if row[2] < tail[0][0]]
    if (len(train) < min_training_samples or len(calibration) < min_calibration_samples
            or len(tail) < min_tail_samples):
        raise ValueError("chronological partitions are below the configured minimum sample sizes")
    x_train = np.vstack([row[4] for row in train])
    y_train = np.asarray([row[5] for row in train], dtype=int)
    x_cal = np.vstack([row[4] for row in calibration])
    y_cal = np.asarray([row[5] for row in calibration], dtype=int)
    x_tail = np.vstack([row[4] for row in tail])
    y_tail = np.asarray([row[5] for row in tail], dtype=int)
    if len(np.unique(y_train)) != 2 or len(np.unique(y_cal)) != 2:
        raise ValueError("training and calibration windows must each contain both outcomes")
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=0)
    model.fit((x_train - mean) / scale, y_train)
    cal_logits = model.decision_function((x_cal - mean) / scale).reshape(-1, 1)
    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000, random_state=0)
    platt.fit(cal_logits, y_cal)
    tail_logits = model.decision_function((x_tail - mean) / scale)
    probabilities = _sigmoid(platt.coef_[0, 0] * tail_logits + platt.intercept_[0])
    base_rate = float(y_train.mean())
    tail_brier = float(brier_score_loss(y_tail, probabilities))
    tail_log_loss = float(log_loss(y_tail, probabilities, labels=[0, 1]))
    base_probabilities = np.full(len(y_tail), np.clip(base_rate, 1e-6, 1 - 1e-6))
    base_brier = float(brier_score_loss(y_tail, base_probabilities))
    base_log_loss = float(log_loss(y_tail, base_probabilities, labels=[0, 1]))
    payload = [{"trade_id": row[3], "feature_time": row[1].isoformat(),
                "entry_time": row[0].isoformat(), "outcome_time": row[2].isoformat(),
                "features": row[4].tolist(), "target_first": row[5]} for row in clean]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode()).hexdigest()
    return ProbabilityArtifact(
        engine=engine, direction=direction, feature_names=feature_names,
        mean=tuple(float(x) for x in mean), scale=tuple(float(x) for x in scale),
        coefficients=tuple(float(x) for x in model.coef_[0]),
        intercept=float(model.intercept_[0]),
        platt_coefficient=float(platt.coef_[0, 0]),
        platt_intercept=float(platt.intercept_[0]),
        training_samples=len(train), training_base_rate=base_rate,
        calibration_samples=len(calibration),
        search_tail_samples=len(tail), search_tail_brier=tail_brier,
        search_tail_log_loss=tail_log_loss,
        search_tail_base_rate_brier=base_brier,
        search_tail_base_rate_log_loss=base_log_loss,
        search_start=clean[0][0].isoformat(), fitted_through=train[-1][0].isoformat(),
        evaluation_through=tail[-1][0].isoformat(), training_data_sha256=digest,
    )


def evaluate_probability_artifact(artifact: ProbabilityArtifact, rows: Iterable[Mapping], *,
                                  partition: str = "validation") -> dict:
    """Evaluate a frozen artifact on SEARCH/VALIDATION; never tune from results."""
    if partition != "validation":
        raise ValueError("frozen artifact evaluation requires the validation partition")
    clean = _clean_rows(rows, artifact.engine, artifact.direction,
                        artifact.feature_names, partition)
    if not clean:
        raise ValueError("no matching validation rows")
    labels = np.asarray([row[5] for row in clean], dtype=int)
    probs = np.asarray([artifact.predict_target_first(
        dict(zip(artifact.feature_names, row[4]))) for row in clean])
    baseline = np.full(len(labels), np.clip(artifact.training_base_rate, 1e-6, 1 - 1e-6))
    return {
        "partition": partition, "engine": artifact.engine,
        "direction": artifact.direction, "sample_count": len(clean),
        "target_first_rate": float(labels.mean()),
        "brier_score": float(brier_score_loss(labels, probs)),
        "log_loss": float(log_loss(labels, probs, labels=[0, 1])),
        "base_rate_brier_score": float(brier_score_loss(labels, baseline)),
        "base_rate_log_loss": float(log_loss(labels, baseline, labels=[0, 1])),
        "probabilities": probs.tolist(),
        "trade_ids": [row[3] for row in clean],
    }


def save_probability_artifact(artifact: ProbabilityArtifact, path: str) -> str:
    """Atomically save a non-secret JSON artifact and return its content hash."""
    target = os.path.abspath(os.fspath(path))
    directory = os.path.dirname(target)
    os.makedirs(directory, exist_ok=True)
    payload = json.dumps(artifact.to_dict(), sort_keys=True, indent=2,
                         allow_nan=False) + "\n"
    digest = hashlib.sha256(payload.encode()).hexdigest()
    fd, temporary = tempfile.mkstemp(dir=directory, prefix=".probability_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return digest


def load_probability_artifact(path: str) -> ProbabilityArtifact:
    with open(path, encoding="utf-8") as stream:
        value = json.load(stream)
    artifact = ProbabilityArtifact.from_dict(value)
    if artifact.engine not in ENGINE_FEATURES or artifact.feature_names != ENGINE_FEATURES[artifact.engine]:
        raise ValueError("probability artifact schema does not match this code version")
    if artifact.production_approved:
        raise ValueError("research artifacts cannot carry production approval")
    return artifact


def net_expected_value(probability: float, average_net_win: float,
                       average_net_loss: float) -> float:
    """Expected net return using already cost-adjusted conditional outcomes."""
    p, win, loss = map(float, (probability, average_net_win, average_net_loss))
    if (not all(math.isfinite(value) for value in (p, win, loss)) or
            not 0 <= p <= 1 or win < 0 or loss < 0):
        raise ValueError("invalid probability or net outcome magnitudes")
    return p * win - (1.0 - p) * loss
