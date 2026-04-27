"""
WaterMood AI – Prediction Agent (Stage 4)
==========================================
Wraps HydrationMoodModel for use in the agent pipeline.
"""
import logging
from ml.models import HydrationMoodModel

logger = logging.getLogger(__name__)


class PredictionAgent:
    def __init__(self, ml_model: HydrationMoodModel = None):
        self.model = ml_model or HydrationMoodModel()
        if not self.model.is_trained:
            self.model.train()

    def run(self, features: dict) -> dict:
        result = self.model.predict({
            "glasses":    features.get("glasses", 3),
            "sleep":      features.get("sleep", 7),
            "activity":   features.get("activity", "low"),
            "weather":    features.get("weather", "sunny"),
            "mood_text":  features.get("mood", "neutral"),
        })
        logger.info("PredictionAgent: hydration=%d mood=%d stability=%s risk=%s",
                    result["hydration_score"], result["mood_score"],
                    result["mood_stability"], result["risk_level"])
        return result