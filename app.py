"""
WaterMood AI - Main Flask Application
======================================
Multi-agent AI/ML system for hydration-mood analysis.
Run: python app.py
"""

import os
import json
import logging
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv

# ✅ FIXED IMPORTS (removed wrong folder assumptions)
from pipeline import AgentPipeline
from pattern_agent import PatternAgent
from ml.models import HydrationMoodModel  # <-- FIXED HERE

# ⚠️ OPTIONAL (only if files exist)
try:
    from explanation_agent import ExplanationAgent
except:
    ExplanationAgent = None

try:
    from learning_agent import LearningAgent
except:
    LearningAgent = None


# ── Setup ─────────────────────────────────────────────
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder="static")
CORS(app)

# ── In-memory stores ──────────────────────────────────
_history = []
_feedback = []

# ── ML Model ─────────────────────────────────────────
_ml_model = HydrationMoodModel()
_ml_model.train()
logger.info("ML model ready.")

DATA_FILE = os.path.join(os.path.dirname(__file__), "data", "history.json")

def _load_history():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE) as f:
            return json.load(f)
    return []

def _save_history(records):
    os.makedirs(os.path.dirname(DATA_FILE), exist_ok=True)
    with open(DATA_FILE, "w") as f:
        json.dump(records, f, indent=2, default=str)

_history = _load_history()

# ── Routes ───────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory("static", filename)


# ── ANALYZE ──────────────────────────────────────────
@app.route("/api/analyze", methods=["POST"])
def analyze():
    raw = request.json or {}
    logger.info("Analyze request: %s", raw)

    pipeline = AgentPipeline(ml_model=_ml_model)
    result = pipeline.run(raw)

    record = {
        "id": len(_history) + 1,
        "date": datetime.now().isoformat(),
        "input": raw,
        "analysis": result,
    }
    _history.append(record)
    _save_history(_history)

    return jsonify({"status": "ok", "record_id": record["id"], "result": result})


# ── HISTORY ──────────────────────────────────────────
@app.route("/api/history", methods=["GET"])
def get_history():
    last7 = _history[-7:]
    weekly = []

    for rec in last7:
        weekly.append({
            "day": datetime.fromisoformat(rec["date"]).strftime("%a"),
            "date": rec["date"][:10],
            "hydration_score": rec["analysis"].get("hydration_score", 0),
            "mood_score": rec["analysis"].get("mood_score", 0),
            "glasses": rec["input"].get("glasses", 0),
            "sleep": rec["input"].get("sleep", 0),
        })

    return jsonify(weekly)


# ── CHAT (safe fallback) ─────────────────────────────
@app.route("/api/chat", methods=["POST"])
def chat():
    if ExplanationAgent is None:
        return jsonify({"response": "Chat feature not available yet."})

    body = request.json or {}
    messages = body.get("messages", [])
    context = body.get("context", {})

    agent = ExplanationAgent()
    reply = agent.chat(messages, context)

    return jsonify({"response": reply})


# ── INSIGHTS ─────────────────────────────────────────
@app.route("/api/insights", methods=["GET"])
def insights():
    if len(_history) < 2:
        return jsonify({
            "correlation": None,
            "patterns": [],
            "message": "Add more data to see insights"
        })

    agent = PatternAgent()
    result = agent.analyze_history(_history)

    return jsonify(result)


# ── FEEDBACK ─────────────────────────────────────────
@app.route("/api/feedback", methods=["POST"])
def feedback():
    body = request.json or {}
    _feedback.append({**body, "timestamp": datetime.now().isoformat()})

    if LearningAgent:
        agent = LearningAgent()
        agent.update(_feedback)

    return jsonify({"status": "ok"})


# ── PREDICT ──────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def predict():
    raw = request.json or {}

    features = {
        "glasses": float(raw.get("glasses", 3)),
        "sleep": float(raw.get("sleep", 7)),
        "activity": raw.get("activity", "low"),
        "weather": raw.get("weather", "sunny"),
        "mood_text": raw.get("mood", "neutral"),
    }

    prediction = _ml_model.predict(features)
    return jsonify(prediction)


# ── RUN ──────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    debug = True

    logger.info(f"Running on http://127.0.0.1:{port}")
    app.run(debug=debug, port=port)