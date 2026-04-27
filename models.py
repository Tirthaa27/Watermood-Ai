"""
WaterMood AI – ML Models
=========================
Components
----------
- HydrationMoodModel  : RandomForestClassifier (mood stability) +
                        Linear hydration-score formula
- TrendAnalyzer       : NumPy/Pandas time-series trend detection
- SyntheticDataGen    : Generates labelled training data
"""

import os
import logging
import pickle
import numpy as np
import pandas as pd
from typing import Optional

from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, mean_absolute_error

logger = logging.getLogger(__name__)

# ── Encoders ─────────────────────────────────────────────────────────────────
MOOD_MAP      = {"energized": 5, "calm": 4, "neutral": 3, "tired": 2, "irritated": 1, "anxious": 0}
ACTIVITY_MAP  = {"high": 3, "moderate": 2, "low": 1}
WEATHER_MAP   = {"sunny": 3, "cloudy": 2, "rainy": 1, "hot": 0, "cold": 2}
STABILITY_MAP = {0: "Low", 1: "Medium", 2: "High"}


# ── Synthetic data generator ──────────────────────────────────────────────────
class SyntheticDataGen:
    """
    Generates realistic labelled training data based on domain rules.
    Uses rule-based heuristics + Gaussian noise to mimic real-world patterns.
    """

    @staticmethod
    def generate(n: int = 2000, seed: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(seed)

        glasses  = rng.uniform(1, 12, n)
        sleep    = rng.uniform(3, 10, n)
        activity = rng.choice([1, 2, 3], n, p=[0.4, 0.4, 0.2])
        weather  = rng.choice([0, 1, 2, 3], n, p=[0.2, 0.2, 0.4, 0.2])
        mood_num = rng.choice([0, 1, 2, 3, 4, 5], n)

        # Rule-based hydration score (0-100)
        goal = 8
        hydration_score = np.clip(
            (glasses / goal) * 60
            + (sleep / 8) * 20
            + (activity - 1) * 5
            + rng.normal(0, 5, n),
            0, 100,
        ).astype(int)

        # Mood score (0-100)
        mood_score = np.clip(
            hydration_score * 0.5
            + (sleep / 8) * 25
            + mood_num * 4
            + (activity - 1) * 3
            + rng.normal(0, 6, n),
            0, 100,
        ).astype(int)

        # Mood stability label  (0=Low, 1=Medium, 2=High)
        stability = np.where(
            mood_score >= 65, 2,
            np.where(mood_score >= 40, 1, 0)
        )

        # Risk level label  (0=Low, 1=Medium, 2=High)
        risk = np.where(
            hydration_score < 40, 2,
            np.where(hydration_score < 65, 1, 0)
        )

        df = pd.DataFrame({
            "glasses": glasses,
            "sleep": sleep,
            "activity": activity,
            "weather": weather,
            "mood_num": mood_num,
            "hydration_score": hydration_score,
            "mood_score": mood_score,
            "stability": stability,
            "risk": risk,
        })
        return df


# ── Main ML model ──────────────────────────────────────────────────────────────
class HydrationMoodModel:
    """
    Dual-model pipeline:
      1. RandomForestClassifier  → mood_stability & risk_level
      2. GradientBoostingRegressor → mood_score
    """

    MODEL_PATH = os.path.join(os.path.dirname(__file__), "saved_model.pkl")

    def __init__(self):
        self.clf: Optional[Pipeline]       = None   # stability classifier
        self.reg: Optional[Pipeline]       = None   # mood score regressor
        self.risk_clf: Optional[Pipeline]  = None   # risk classifier
        self.is_trained: bool              = False

    # ── Feature engineering ────────────────────────────────────────────────
    @staticmethod
    def _build_features(row: dict) -> np.ndarray:
        glasses  = float(row.get("glasses", 3))
        sleep    = float(row.get("sleep", 7))
        activity = ACTIVITY_MAP.get(str(row.get("activity", "low")), 1)
        weather  = WEATHER_MAP.get(str(row.get("weather", "sunny")), 2)
        mood_num = MOOD_MAP.get(str(row.get("mood_text", "neutral")), 3)

        # Derived features
        hydration_raw = (glasses / 8) * 60 + (sleep / 8) * 20 + (activity - 1) * 5
        sleep_quality = min(sleep / 8, 1.25)
        activity_boost = (activity - 1) * 3
        weather_penalty = -3 if weather == 0 else 0   # hot weather → dehydration risk

        return np.array([[
            glasses, sleep, activity, weather, mood_num,
            hydration_raw, sleep_quality, activity_boost, weather_penalty,
        ]])

    # ── Training ───────────────────────────────────────────────────────────
    def train(self):
        if os.path.exists(self.MODEL_PATH):
            self._load()
            logger.info("Loaded pre-trained ML model from disk.")
            return

        logger.info("Training ML models on synthetic data…")
        df = SyntheticDataGen.generate(n=2000)

        X = df[["glasses", "sleep", "activity", "weather", "mood_num"]].values

        # Extra engineered features
        hydration_raw = (df["glasses"] / 8) * 60 + (df["sleep"] / 8) * 20 + (df["activity"] - 1) * 5
        sleep_quality = (df["sleep"] / 8).clip(upper=1.25)
        activity_boost = (df["activity"] - 1) * 3
        weather_penalty = np.where(df["weather"] == 0, -3, 0)

        X_ext = np.column_stack([X, hydration_raw, sleep_quality, activity_boost, weather_penalty])
        y_stab = df["stability"].values
        y_risk = df["risk"].values
        y_mood = df["mood_score"].values

        X_tr, X_te, ys_tr, ys_te, yr_tr, yr_te, ym_tr, ym_te = train_test_split(
            X_ext, y_stab, y_risk, y_mood, test_size=0.2, random_state=42
        )

        # Stability classifier
        self.clf = Pipeline([
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(
                n_estimators=150, max_depth=8,
                class_weight="balanced", random_state=42
            )),
        ])
        self.clf.fit(X_tr, ys_tr)
        logger.info("Stability classifier:\n%s", classification_report(ys_te, self.clf.predict(X_te)))

        # Risk classifier
        self.risk_clf = Pipeline([
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(
                n_estimators=100, max_depth=6,
                class_weight="balanced", random_state=42
            )),
        ])
        self.risk_clf.fit(X_tr, yr_tr)

        # Mood-score regressor
        self.reg = Pipeline([
            ("scaler", StandardScaler()),
            ("gbr", GradientBoostingRegressor(
                n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42
            )),
        ])
        self.reg.fit(X_tr, ym_tr)
        mae = mean_absolute_error(ym_te, self.reg.predict(X_te))
        logger.info("Mood-score regressor MAE: %.2f", mae)

        self.is_trained = True
        self._save()

    # ── Prediction ─────────────────────────────────────────────────────────
    def predict(self, features: dict) -> dict:
        if not self.is_trained:
            self.train()

        X = self._build_features(features)
        glasses = float(features.get("glasses", 3))
        sleep   = float(features.get("sleep", 7))
        activity = ACTIVITY_MAP.get(str(features.get("activity", "low")), 1)
        weather  = WEATHER_MAP.get(str(features.get("weather", "sunny")), 2)

        # Hydration score (deterministic formula)
        weather_pen = -5 if weather == 0 else 0   # hot weather
        hydration_score = int(np.clip(
            (glasses / 8) * 60 + (sleep / 8) * 20 + (activity - 1) * 5 + weather_pen,
            0, 100,
        ))

        # ML predictions
        stab_idx  = int(self.clf.predict(X)[0])
        stab_prob = self.clf.predict_proba(X)[0]
        risk_idx  = int(self.risk_clf.predict(X)[0])
        mood_score = int(np.clip(self.reg.predict(X)[0], 0, 100))

        risk_labels = {0: "Low", 1: "Medium", 2: "High"}

        return {
            "hydration_score": hydration_score,
            "mood_score": mood_score,
            "mood_stability": STABILITY_MAP[stab_idx],
            "stability_confidence": round(float(max(stab_prob)) * 100, 1),
            "risk_level": risk_labels[risk_idx],
        }

    # ── Feature importance ─────────────────────────────────────────────────
    def feature_importance(self) -> dict:
        if not self.is_trained:
            return {}
        names = ["glasses", "sleep", "activity", "weather", "mood_num",
                 "hydration_raw", "sleep_quality", "activity_boost", "weather_penalty"]
        rf = self.clf.named_steps["rf"]
        importances = rf.feature_importances_
        return dict(sorted(zip(names, importances.tolist()), key=lambda x: -x[1]))

    # ── Persistence ────────────────────────────────────────────────────────
    def _save(self):
        os.makedirs(os.path.dirname(self.MODEL_PATH), exist_ok=True)
        with open(self.MODEL_PATH, "wb") as f:
            pickle.dump({"clf": self.clf, "reg": self.reg, "risk_clf": self.risk_clf}, f)
        logger.info("Model saved to %s", self.MODEL_PATH)

    def _load(self):
        with open(self.MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)
        self.clf      = bundle["clf"]
        self.reg      = bundle["reg"]
        self.risk_clf = bundle["risk_clf"]
        self.is_trained = True


# ── Time-series trend analyzer ─────────────────────────────────────────────────
class TrendAnalyzer:
    """
    Uses NumPy linear regression to detect 7-day trends.
    Returns slope, direction, and magnitude for each metric.
    """

    @staticmethod
    def analyze(records: list[dict]) -> dict:
        if len(records) < 2:
            return {"hydration_trend": "insufficient data", "mood_trend": "insufficient data"}

        hydration = [r["analysis"].get("hydration_score", 0) for r in records]
        mood      = [r["analysis"].get("mood_score", 0)      for r in records]
        x         = np.arange(len(records), dtype=float)

        def linear_trend(y: list) -> dict:
            y_arr  = np.array(y, dtype=float)
            coeffs = np.polyfit(x, y_arr, deg=1)
            slope  = round(float(coeffs[0]), 2)
            if slope >  0.5: direction = "improving"
            elif slope < -0.5: direction = "declining"
            else:             direction = "stable"
            return {
                "slope": slope,
                "direction": direction,
                "start": round(float(y_arr[0]), 1),
                "end":   round(float(y_arr[-1]), 1),
                "delta": round(float(y_arr[-1] - y_arr[0]), 1),
            }

        return {
            "hydration_trend": linear_trend(hydration),
            "mood_trend":      linear_trend(mood),
            "correlation":     round(float(np.corrcoef(hydration, mood)[0, 1]), 3),
        }