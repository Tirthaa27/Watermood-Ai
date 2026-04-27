"""
WaterMood AI – Configuration
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    # ───────── LLM CONFIG ─────────
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
    LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-4-20250514")
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", 1024))

    # ───────── ML CONFIG ─────────
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    ML_MODEL_PATH = os.path.join(BASE_DIR, "ml", "saved_model.pkl")
    SYNTHETIC_SAMPLES = int(os.getenv("SYNTHETIC_SAMPLES", 2000))

    # Ensure ML folder exists (prevents crash)
    os.makedirs(os.path.dirname(ML_MODEL_PATH), exist_ok=True)

    # ───────── APP CONFIG ─────────
    SECRET_KEY = os.getenv("SECRET_KEY", "watermood-dev-secret")
    DEBUG = os.getenv("FLASK_DEBUG", "true").lower() == "true"
    PORT = int(os.getenv("PORT", 5000))

    # ───────── HYDRATION SETTINGS ─────────
    DAILY_GLASS_GOAL = 8
    LOW_HYDRATION_THRESHOLD = 50
    HIGH_HYDRATION_THRESHOLD = 75


# Global config object
config = Config()