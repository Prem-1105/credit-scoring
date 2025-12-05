from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest


# -------------------------------------------------------------------------
# Configuration Class
# -------------------------------------------------------------------------
@dataclass
class BehaviorAdaptiveConfig:
    base_weight: float = 0.5          # static model contribution
    behavior_weight: float = 0.35     # recent behavior contribution
    anomaly_weight: float = 0.15      # anomaly score contribution
    min_score: int = 300
    max_score: int = 900


# -------------------------------------------------------------------------
# Behavior-Adaptive Credit Model
# -------------------------------------------------------------------------
class BehaviorAdaptiveCreditModel:
    """
    Advanced dynamic creditworthiness model.
    Combines:
      - Base ML credit risk model
      - Rule-based behavior scoring
      - IsolationForest anomaly detection
    Produces:
      - Composite credit score
      - Base / behavior / anomaly components
      - Full explanation dictionary
    """

    def __init__(self, config: Optional[BehaviorAdaptiveConfig] = None):
        self.config = config or BehaviorAdaptiveConfig()

        # Base credit model (can be replaced with XGBoost / LightGBM later)
        self.base_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            random_state=42,
            n_jobs=-1
        )

        # Unsupervised anomaly detector
        self.anomaly_model = IsolationForest(
            n_estimators=150,
            contamination=0.05,
            random_state=42
        )

        # Will be filled during training
        self.static_feature_names: List[str] = []
        self.behavior_feature_names: List[str] = []

        self._behavior_mean = None
        self._behavior_std = None

        self._is_fitted = False
        self._anomaly_fitted = False

    # ---------------------------------------------------------------------
    # Utility methods
    # ---------------------------------------------------------------------
    def _scale_behavior(self, vec: np.ndarray) -> np.ndarray:
        if self._behavior_mean is None or self._behavior_std is None:
            return vec
        std = np.where(self._behavior_std == 0, 1, self._behavior_std)
        return (vec - self._behavior_mean) / std

    def _prob_to_score(self, p: float) -> float:
        """Convert default probability to credit score range."""
        cfg = self.config
        p = np.clip(p, 1e-6, 1 - 1e-6)
        good_prob = 1 - p
        score = cfg.min_score + good_prob * (cfg.max_score - cfg.min_score)
        return float(score)

    # ---------------------------------------------------------------------
    # Training
    # ---------------------------------------------------------------------
    def fit(
        self,
        static_features: np.ndarray,
        behavior_features: np.ndarray,
        y_labels: np.ndarray,
        static_feature_names: List[str],
        behavior_feature_names: List[str]
    ) -> "BehaviorAdaptiveCreditModel":

        self.static_feature_names = static_feature_names
        self.behavior_feature_names = behavior_feature_names

        # Base model training
        X = np.hstack([static_features, behavior_features])
        self.base_model.fit(X, y_labels)

        # Behavior reference stats
        self._behavior_mean = behavior_features.mean(axis=0)
        self._behavior_std = behavior_features.std(axis=0)

        # Anomaly detector training
        scaled = self._scale_behavior(behavior_features)
        self.anomaly_model.fit(scaled)

        self._is_fitted = True
        self._anomaly_fitted = True

        return self

    # ---------------------------------------------------------------------
    # Online update (optional)
    # ---------------------------------------------------------------------
    def update_behavior_reference(self, behavior_features: np.ndarray) -> None:
        """Update reference distribution for drift handling."""
        self._behavior_mean = behavior_features.mean(axis=0)
        self._behavior_std = behavior_features.std(axis=0)

        scaled = self._scale_behavior(behavior_features)
        self.anomaly_model.fit(scaled)
        self._anomaly_fitted = True

    # ---------------------------------------------------------------------
    # Main Scoring Method
    # ---------------------------------------------------------------------
    def predict_score(
        self,
        static_feature_vector: Dict[str, float],
        behavior_feature_vector: Dict[str, float],
    ) -> Dict[str, Any]:

        if not self._is_fitted:
            raise RuntimeError("Model is not trained yet.")

        # Prepare vectors in correct order
        static_vec = np.array([
            static_feature_vector.get(name, 0.0)
            for name in self.static_feature_names
        ]).reshape(1, -1)

        behavior_vec = np.array([
            behavior_feature_vector.get(name, 0.0)
            for name in self.behavior_feature_names
        ]).reshape(1, -1)

        # ------------------ Base score ------------------
        X = np.hstack([static_vec, behavior_vec])
        default_prob = float(self.base_model.predict_proba(X)[0, 1])
        base_score = self._prob_to_score(default_prob)

        # ------------------ Behavior score ------------------
        behavior_score, behavior_explain = self._compute_behavior_score(
            behavior_feature_vector
        )

        # ------------------ Anomaly score ------------------
        anomaly_score, anomaly_explain = self._compute_anomaly_penalty(behavior_vec)

        # ------------------ Composite final score ------------------
        cfg = self.config
        final_score = (
            cfg.base_weight * base_score +
            cfg.behavior_weight * behavior_score +
            cfg.anomaly_weight * anomaly_score
        )

        final_score = float(
            np.clip(final_score, cfg.min_score, cfg.max_score)
        )

        return {
            "credit_score": round(final_score, 1),
            "components": {
                "base_score": round(base_score, 1),
                "behavior_score": round(behavior_score, 1),
                "anomaly_score": round(anomaly_score, 1),
            },
            "explanation": {
                "base_model": {
                    "default_probability": default_prob,
                    "base_score": base_score
                },
                "behavior": behavior_explain,
                "anomaly": anomaly_explain
            }
        }

    # ---------------------------------------------------------------------
    # Behavior scoring rules
    # ---------------------------------------------------------------------
    def _compute_behavior_score(
        self,
        behavior: Dict[str, float]
    ) -> Tuple[float, Dict[str, Any]]:

        cfg = self.config
        score = (cfg.min_score + cfg.max_score) / 2  # midpoint

        contributions = {}

        # 1. Credit utilization
        util = behavior.get("utilization_rate", 0.3)
        if util < 0.3:      delta = +40
        elif util < 0.6:    delta = 0
        elif util < 0.9:    delta = -40
        else:               delta = -80
        score += delta
        contributions["utilization_rate"] = delta

        # 2. On-time payment ratio
        otp = behavior.get("on_time_payment_ratio", 0.9)
        if otp > 0.98:      delta = +60
        elif otp > 0.9:     delta = +20
        elif otp > 0.75:    delta = -20
        else:               delta = -60
        score += delta
        contributions["on_time_payment_ratio"] = delta

        # 3. Recent delinquencies
        d30 = behavior.get("recent_delinquencies_30d", 0)
        if d30 == 0:        delta = +20
        elif d30 == 1:      delta = -40
        else:               delta = -80
        score += delta
        contributions["recent_delinquencies_30d"] = delta

        # 4. Avg transaction amount
        avg_txn = behavior.get("avg_txn_amount_30d", 1000)
        if avg_txn < 500:       delta = -10
        elif avg_txn < 5000:    delta = 0
        else:                   delta = +10
        score += delta
        contributions["avg_txn_amount_30d"] = delta

        score = float(np.clip(score, cfg.min_score, cfg.max_score))

        explain = {
            "behavior_score_raw": score,
            "feature_contributions": contributions,
        }
        return score, explain

    # ---------------------------------------------------------------------
    # Anomaly Scoring
    # ---------------------------------------------------------------------
    def _compute_anomaly_penalty(
        self,
        behavior_vec: np.ndarray
    ) -> Tuple[float, Dict[str, Any]]:

        cfg = self.config
        mid = (cfg.min_score + cfg.max_score) / 2

        if not self._anomaly_fitted:
            return mid, {
                "is_anomalous": False,
                "raw_anomaly_score": None,
                "anomaly_score": mid
            }

        scaled = self._scale_behavior(behavior_vec)
        raw = float(self.anomaly_model.decision_function(scaled)[0])

        # Normalize decision_function output
        norm = np.clip(raw + 0.5, 0, 1)
        anomaly_score = cfg.min_score + norm * (cfg.max_score - cfg.min_score)

        is_anomalous = raw < 0

        return anomaly_score, {
            "is_anomalous": is_anomalous,
            "raw_anomaly_score": raw,
            "anomaly_score": anomaly_score
        }
