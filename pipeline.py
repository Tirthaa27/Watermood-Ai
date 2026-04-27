"""
WaterMood AI – Agent Pipeline Coordinator
==========================================
Orchestrates the 9-agent pipeline in sequence and streams
status updates back to the caller.

Pipeline stages
---------------
1. InputAgent          – validate & normalise raw request
2. PreprocessAgent     – feature engineering
3. PatternAgent        – correlation & trend detection
4. PredictionAgent     – ML classification + regression
5. RAGAgent            – retrieve relevant wellness knowledge
6. RecommendationAgent – generate personalised recommendations
7. ExplanationAgent    – LLM-based natural language summary
8. FeedbackAgent       – incorporate stored feedback signals
9. LearningAgent       – adapt weights / log adaptation
"""

import time
import logging
from typing import Optional

from input_agent import InputAgent, PreprocessAgent, PatternAgent
from prediction_agent import PredictionAgent
from ml.models import HydrationMoodModel

class DummyAgent:
    def run(self, **kwargs): return {}

try:
    from rag_agent import RAGAgent
except ImportError:
    RAGAgent = DummyAgent

try:
    from recommendation_agent import RecommendationAgent
except ImportError:
    RecommendationAgent = DummyAgent

try:
    from explanation_agent import ExplanationAgent
except ImportError:
    ExplanationAgent = DummyAgent

try:
    from feedback_agent import FeedbackAgent
except ImportError:
    FeedbackAgent = DummyAgent

try:
    from learning_agent import LearningAgent
except ImportError:
    LearningAgent = DummyAgent

logger = logging.getLogger(__name__)


class AgentPipeline:
    """Runs all agents in sequence and aggregates their outputs."""

    def __init__(self, ml_model: Optional[HydrationMoodModel] = None):
        self.ml_model = ml_model or HydrationMoodModel()
        if not self.ml_model.is_trained:
            self.ml_model.train()

    def run(self, raw_input: dict) -> dict:
        """
        Execute full 9-agent pipeline.

        Parameters
        ----------
        raw_input : dict with keys glasses, sleep, mood, activity, weather

        Returns
        -------
        Comprehensive analysis dict consumed by the frontend.
        """
        pipeline_start = time.time()
        context: dict = {}
        agent_logs: list[dict] = []

        def _run_agent(agent, stage: str, **kwargs):
            t0 = time.time()
            try:
                result = agent.run(**kwargs)
                elapsed = round(time.time() - t0, 3)
                agent_logs.append({
                    "stage": stage,
                    "status": "success",
                    "elapsed_s": elapsed,
                    "output_keys": list(result.keys()) if isinstance(result, dict) else [],
                })
                logger.info("[%s] ✓ %.3fs", stage, elapsed)
                return result
            except Exception as exc:
                logger.error("[%s] ✗ %s", stage, exc)
                agent_logs.append({"stage": stage, "status": "error", "error": str(exc)})
                return {}

        # ── Stage 1: Input ──────────────────────────────────────────────────
        input_result = _run_agent(InputAgent(), "InputAgent", raw=raw_input)
        context.update(input_result)

        # ── Stage 2: Preprocess ─────────────────────────────────────────────
        preprocess_result = _run_agent(PreprocessAgent(), "PreprocessAgent", validated=context)
        context.update(preprocess_result)

        # ── Stage 3: Pattern Analysis ───────────────────────────────────────
        pattern_result = _run_agent(PatternAgent(), "PatternAgent", features=context)
        context.update(pattern_result)

        # ── Stage 4: ML Prediction ──────────────────────────────────────────
        pred_result = _run_agent(
            PredictionAgent(self.ml_model), "PredictionAgent", features=context
        )
        context.update(pred_result)

        # ── Stage 5: RAG Retrieval ──────────────────────────────────────────
        rag_result = _run_agent(RAGAgent(), "RAGAgent", context=context)
        context.update(rag_result)

        # ── Stage 6: Recommendations ────────────────────────────────────────
        rec_result = _run_agent(
            RecommendationAgent(), "RecommendationAgent", context=context
        )
        context.update(rec_result)

        # ── Stage 7: Explanation (LLM) ──────────────────────────────────────
        exp_result = _run_agent(ExplanationAgent(), "ExplanationAgent", context=context)
        context.update(exp_result)

        # ── Stage 8: Feedback ───────────────────────────────────────────────
        fb_result = _run_agent(FeedbackAgent(), "FeedbackAgent", context=context)
        context.update(fb_result)

        # ── Stage 9: Learning ───────────────────────────────────────────────
        learn_result = _run_agent(LearningAgent(), "LearningAgent", context=context)
        context.update(learn_result)

        # ── Assemble final output ───────────────────────────────────────────
        total_elapsed = round(time.time() - pipeline_start, 3)
        output = {
            "hydration_score":        context.get("hydration_score", 0),
            "mood_score":             context.get("mood_score", 0),
            "mood_stability":         context.get("mood_stability", "Low"),
            "risk_level":             context.get("risk_level", "Medium"),
            "stability_confidence":   context.get("stability_confidence", 0.0),
            "summary":                context.get("summary", ""),
            "insights":               context.get("insights", []),
            "recommendations":        context.get("recommendations", []),
            "sustainability_tip":     context.get("sustainability_tip", ""),
            "rag_sources":            context.get("rag_sources", []),
            "pattern_flags":          context.get("pattern_flags", []),
            "feedback_adjustment":    context.get("feedback_adjustment", 0),
            "learning_notes":         context.get("learning_notes", ""),
            "agent_logs":             agent_logs,
            "pipeline_elapsed_s":     total_elapsed,
        }
        logger.info("Pipeline complete in %.3fs", total_elapsed)
        return output