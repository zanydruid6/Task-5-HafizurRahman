"""
ml_predictor.py
-----------------
Regression layer (P2). Predicts gamma pass rate (%) from the complexity
feature vector using a Gradient Boosting Regressor (robust to modest sample
sizes and non-linear relationships, and gives feature importances for
interpretability -- important in a clinical decision-support context).

The model ships pre-trained on the synthetic bootstrap dataset so the app
works immediately. As soon as a physicist imports a CSV of real
plan-features + measured gamma pass rates (via the GUI), `retrain()` swaps
in a model trained on real institutional data, which is what should
actually be trusted clinically.
"""

from __future__ import annotations
import os
import json
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Optional

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

FEATURE_COLUMNS = [
    "n_beams", "total_mu", "mean_mcs", "mean_lsv", "mean_aav",
    "mean_leaf_travel_mm", "mean_small_aperture_score", "mean_edge_metric",
    "mean_plan_irregularity", "mean_mu_per_cp", "mean_gantry_speed_variability",
]

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "gamma_predictor.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics.json")


@dataclass
class TrainingReport:
    r2: float
    mae: float
    cv_r2_mean: float
    cv_r2_std: float
    n_train: int
    n_test: int
    trained_on: str   # "synthetic" or "institutional"


class GammaPassPredictor:
    def __init__(self):
        self.model: Optional[GradientBoostingRegressor] = None
        self.metrics: Optional[TrainingReport] = None
        self.trained_on = "untrained"

    def train(self, df: pd.DataFrame, source_label: str = "synthetic") -> TrainingReport:
        X = df[FEATURE_COLUMNS].values
        y = df["gamma_pass_rate"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.05, max_depth=3,
            subsample=0.8, random_state=42,
        )
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)

        cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")

        self.model = model
        self.trained_on = source_label
        self.metrics = TrainingReport(
            r2=round(float(r2), 3),
            mae=round(float(mae), 2),
            cv_r2_mean=round(float(np.mean(cv_scores)), 3),
            cv_r2_std=round(float(np.std(cv_scores)), 3),
            n_train=len(X_train), n_test=len(X_test),
            trained_on=source_label,
        )
        self._save()
        return self.metrics

    def predict(self, plan_features: Dict) -> Dict:
        if self.model is None:
            raise RuntimeError("Model not trained/loaded yet.")
        x = np.array([[plan_features.get(c, 0.0) for c in FEATURE_COLUMNS]])
        pred = float(self.model.predict(x)[0])
        pred = float(np.clip(pred, 0, 100))

        # Simple prediction interval proxy using individual tree spread
        try:
            staged = np.array([
                np.clip(p, 0, 100) for p in
                [tree[0].predict(x)[0] for tree in self.model.estimators_]
            ])
            uncertainty = float(np.std(staged))
        except Exception:
            uncertainty = 1.5

        importances = dict(zip(FEATURE_COLUMNS, self.model.feature_importances_.tolist()))
        top_drivers = sorted(importances.items(), key=lambda kv: -kv[1])[:4]

        return {
            "predicted_gamma_pass_rate": round(pred, 1),
            "uncertainty_pm": round(uncertainty, 1),
            "top_drivers": top_drivers,
            "model_trained_on": self.trained_on,
            "model_r2": self.metrics.r2 if self.metrics else None,
        }

    def _save(self):
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(self.model, MODEL_PATH)
        with open(METRICS_PATH, "w") as f:
            json.dump(self.metrics.__dict__ if self.metrics else {}, f)

    def load(self) -> bool:
        if os.path.exists(MODEL_PATH):
            self.model = joblib.load(MODEL_PATH)
            if os.path.exists(METRICS_PATH):
                with open(METRICS_PATH) as f:
                    d = json.load(f)
                    if d:
                        self.metrics = TrainingReport(**d)
                        self.trained_on = d.get("trained_on", "unknown")
            return True
        return False
