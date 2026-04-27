"""
WaterMood AI – Individual Agents (Stages 1-4, 6, 8-9)
=======================================================
InputAgent          – validate and sanitise raw user input
PreprocessAgent     – feature engineering and normalisation
PatternAgent        – correlation & rule-based pattern flags
PredictionAgent     – wraps HydrationMoodModel for pipeline use
RecommendationAgent – rule + score-based personalised advice
FeedbackAgent       – adjusts outputs using stored feedback
LearningAgent       – logs adaptation notes and drift tracking
"""

import logging
from datetime import datetime

logger = logging.getLogger(__name__)

# ── Allowed value maps ────────────────────────────────────────────────────────
VALID_MOODS      = {"energized", "calm", "neutral", "tired", "irritated", "anxious"}
VALID_ACTIVITIES = {"low", "moderate", "high"}
VALID_WEATHER    = {"sunny", "cloudy", "hot", "cold", "rainy"}

MOOD_SCORE_MAP   = {"energized": 85, "calm": 75, "neutral": 55, "tired": 35, "irritated": 25, "anxious": 20}
ACTIVITY_MAP     = {"high": 3, "moderate": 2, "low": 1}
WEATHER_MAP      = {"sunny": 3, "cloudy": 2, "rainy": 1, "hot": 0, "cold": 2}


# ══════════════════════════════════════════════════════════════════════════════
# Stage 1: Input Agent
# ══════════════════════════════════════════════════════════════════════════════
class InputAgent:
    """
    Validates, sanitises, and structures raw user input.
    Applies bounds checking and coerces types.
    """

    def run(self, raw: dict) -> dict:
        errors = []

        # glasses: 1-15
        try:
            glasses = float(raw.get("glasses", 3))
            glasses = max(0.0, min(15.0, glasses))
        except (ValueError, TypeError):
            glasses = 3.0
            errors.append("Invalid glasses value; defaulted to 3.")

        # sleep: 0-24
        try:
            sleep = float(raw.get("sleep", 7))
            sleep = max(0.0, min(24.0, sleep))
        except (ValueError, TypeError):
            sleep = 7.0
            errors.append("Invalid sleep value; defaulted to 7.")

        # mood
        mood = str(raw.get("mood", "neutral")).lower().strip()
        if mood not in VALID_MOODS:
            mood = "neutral"
            errors.append(f"Unknown mood; defaulted to neutral.")

        # activity
        activity = str(raw.get("activity", "low")).lower().strip()
        if activity not in VALID_ACTIVITIES:
            activity = "low"
            errors.append("Unknown activity level; defaulted to low.")

        # weather
        weather = str(raw.get("weather", "sunny")).lower().strip()
        if weather not in VALID_WEATHER:
            weather = "sunny"
            errors.append("Unknown weather; defaulted to sunny.")

        result = {
            "glasses":      glasses,
            "sleep":        sleep,
            "mood":         mood,
            "activity":     activity,
            "weather":      weather,
            "input_errors": errors,
            "input_valid":  len(errors) == 0,
            "logged_at":    datetime.now().isoformat(),
        }
        logger.info("InputAgent: glasses=%.1f sleep=%.1f mood=%s activity=%s weather=%s",
                    glasses, sleep, mood, activity, weather)
        return result


# ══════════════════════════════════════════════════════════════════════════════
# Stage 2: Preprocess Agent
# ══════════════════════════════════════════════════════════════════════════════
class PreprocessAgent:
    """
    Feature engineering:
    - Normalises each feature to 0-1 range
    - Creates derived composite features
    - Flags out-of-range values for downstream agents
    """

    def run(self, validated: dict) -> dict:
        glasses   = float(validated.get("glasses", 3))
        sleep     = float(validated.get("sleep", 7))
        activity  = validated.get("activity", "low")
        weather   = validated.get("weather", "sunny")
        mood      = validated.get("mood", "neutral")

        # Normalised features (0-1)
        glasses_norm   = min(glasses / 8.0, 1.5)   # >8 is bonus
        sleep_norm     = min(sleep   / 8.0, 1.25)
        activity_score = ACTIVITY_MAP.get(activity, 1) / 3.0
        weather_score  = WEATHER_MAP.get(weather, 2)  / 3.0
        mood_baseline  = MOOD_SCORE_MAP.get(mood, 55) / 100.0

        # Derived features
        sleep_debt = max(0.0, (8.0 - sleep) / 8.0)   # how much sleep is missing
        hydration_deficit = max(0.0, (8.0 - glasses) / 8.0)
        weather_stress = 1.0 if weather == "hot" else 0.0

        # Composite wellness index (0-100)
        wellness_index = int(
            (glasses_norm   * 40)
            + (sleep_norm   * 25)
            + (activity_score * 15)
            + (mood_baseline  * 15)
            + (weather_score  * 5)
        )

        return {
            "glasses_norm":      round(glasses_norm, 3),
            "sleep_norm":        round(sleep_norm, 3),
            "activity_score":    round(activity_score, 3),
            "weather_score":     round(weather_score, 3),
            "mood_baseline":     round(mood_baseline, 3),
            "sleep_debt":        round(sleep_debt, 3),
            "hydration_deficit": round(hydration_deficit, 3),
            "weather_stress":    weather_stress,
            "wellness_index":    min(100, wellness_index),
            "mood_text":         mood,   # alias for ML model
        }


# ══════════════════════════════════════════════════════════════════════════════
# Stage 3: Pattern Agent
# ══════════════════════════════════════════════════════════════════════════════
class PatternAgent:
    """
    Rule-based pattern detection and correlation flagging.
    Also provides a `analyze_history` method used by /api/insights.
    """

    def run(self, features: dict) -> dict:
        flags = []
        glasses  = float(features.get("glasses", 3))
        sleep    = float(features.get("sleep", 7))
        activity = features.get("activity", "low")
        weather  = features.get("weather", "sunny")
        mood     = features.get("mood", "neutral")

        if glasses < 4:
            flags.append({
                "flag": "low_intake",
                "severity": "high",
                "message": f"Only {glasses} glasses — significantly below the 8-glass recommendation.",
            })

        if sleep < 6:
            flags.append({
                "flag": "sleep_deprivation",
                "severity": "medium",
                "message": f"{sleep} hours sleep detected — below the 7-9 hour optimal range.",
            })

        if weather == "hot" and glasses < 6:
            flags.append({
                "flag": "heat_dehydration_risk",
                "severity": "high",
                "message": "Hot weather + low water intake = elevated heat-dehydration risk.",
            })

        if mood in ("tired", "irritated", "anxious") and glasses < 5:
            flags.append({
                "flag": "mood_hydration_link",
                "severity": "medium",
                "message": f"'{mood}' mood combined with low hydration is a known dehydration symptom.",
            })

        if activity == "high" and glasses < 7:
            flags.append({
                "flag": "activity_deficit",
                "severity": "medium",
                "message": "High activity requires 7+ glasses; current intake may not compensate sweat loss.",
            })

        return {"pattern_flags": flags, "flags_count": len(flags)}

    def analyze_history(self, history: list[dict]) -> dict:
        """Used by /api/insights to surface trends over stored history."""
        import numpy as np
        from ml.models import TrendAnalyzer

        trend = TrendAnalyzer.analyze(history)
        recent = history[-7:] if len(history) >= 7 else history

        # Find low-intake days that correlate with low mood
        low_both = sum(
            1 for r in recent
            if r["analysis"].get("hydration_score", 100) < 50
            and r["analysis"].get("mood_score", 100) < 50
        )

        patterns = []
        if low_both >= 2:
            patterns.append({
                "type": "correlation",
                "title": "Low Hydration → Low Mood",
                "detail": f"On {low_both}/{len(recent)} days, low hydration directly paired with low mood scores.",
                "severity": "warning",
            })

        ht = trend.get("hydration_trend", {})
        if isinstance(ht, dict) and ht.get("direction") == "improving":
            patterns.append({
                "type": "positive_trend",
                "title": "Hydration Improving",
                "detail": f"Hydration score rose by {ht['delta']} points this week.",
                "severity": "success",
            })
        elif isinstance(ht, dict) and ht.get("direction") == "declining":
            patterns.append({
                "type": "negative_trend",
                "title": "Hydration Declining",
                "detail": f"Hydration dropped {abs(ht['delta'])} points. Review recent days.",
                "severity": "danger",
            })

        return {
            "patterns": patterns,
            "trend": trend,
            "correlation": trend.get("correlation"),
            "sustainability_tips": [
                "Use a reusable bottle — saves ~156 plastic bottles per year.",
                "Drink tap-filtered water; 350× lower carbon footprint than bottled.",
                "Add water-rich foods: cucumber (96%), watermelon (92%).",
            ],
        }