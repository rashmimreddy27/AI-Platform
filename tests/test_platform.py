"""Automated unit & integration tests for ML models, DSP speech engine, NLP, Recommender, and FastAPI."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import database
from backend.main import app
from backend.ml.nlp_evaluator import evaluate_answer
from backend.ml.recommender import build_recommendations
from backend.ml.resume_analyzer import analyze_resume, extract_skills
from backend.ml.speech_analyzer import analyze_speech
from backend.ml.train_models import ensure_models_trained


def _synthesize_test_wav(duration_s: float = 4.0, sr: int = 16000) -> bytes:
    """Create a synthetic 16-bit PCM WAV with voiced modulated segments and silent pauses."""
    t = np.linspace(0, duration_s, int(duration_s * sr), endpoint=False)
    # Time-varying fundamental frequency (135 Hz +/- 22 Hz) with harmonics
    f0 = 135.0 + 22.0 * np.sin(2 * np.pi * 0.6 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    signal = 0.45 * np.sin(phase) + 0.20 * np.sin(2 * phase) + 0.10 * np.sin(3 * phase)

    # Insert two realistic 0.45s pauses within signal bounds to test VAD pause detection
    p1_start, p1_end = int(0.30 * len(signal)), int(0.41 * len(signal))
    p2_start, p2_end = int(0.65 * len(signal)), int(0.76 * len(signal))
    signal[p1_start:p1_end] = 0.002 * np.random.default_rng(1).normal(size=p1_end - p1_start)
    signal[p2_start:p2_end] = 0.002 * np.random.default_rng(2).normal(size=p2_end - p2_start)

    pcm = np.clip(signal * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


@pytest.fixture(autouse=True)
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Redirect SQLite DB writes to a temporary path during tests."""
    test_db = tmp_path / "test_coach.db"
    monkeypatch.setattr(database, "DB_PATH", test_db)
    database.init_db(test_db)
    yield


def test_models_trained_and_metrics_healthy():
    metrics = ensure_models_trained()
    models = metrics["models"]
    assert models["resume_role_classifier"]["cv_accuracy"] >= 0.85
    assert models["star_nlp_evaluator"]["component_cv_accuracy"]["action"] >= 0.85
    assert models["speech_delivery_model"]["holdout_accuracy"] >= 0.85
    assert models["latent_skill_recommender"]["latent_dimensions"] >= 10


def test_resume_analyzer_skills_and_role_prediction():
    ml_resume = (
        "EDUCATION\nB.Tech Computer Science\nEXPERIENCE\n"
        "- Engineered NLP classifier in Python, scikit-learn, PyTorch, and FastAPI, improving F1 by 18%.\n"
        "- Deployed RAG pipeline with FAISS vector database and Docker.\n"
        "PROJECTS\nRecommendation System using TF-IDF embeddings.\n"
        "SKILLS\nPython, machine learning, nlp, scikit-learn, pytorch, llm, rag, fastapi, docker, pandas, numpy, git"
    )
    skills = extract_skills(ml_resume)
    assert "python" in skills["skills"]
    assert "scikit-learn" in skills["skills"]
    assert "fastapi" in skills["skills"]

    result = analyze_resume(ml_resume, target_role_id="ml_ai_engineer")
    assert result["ats_score"] >= 65.0
    assert result["predicted_roles"][0]["role_id"] == "ml_ai_engineer"


def test_speech_dsp_wav_analysis():
    wav_bytes = _synthesize_test_wav(duration_s=4.0)
    transcript = "During my internship I architected a Redis cache that cut p95 latency by 60 percent across ten thousand requests."
    res = analyze_speech(transcript=transcript, audio_bytes=wav_bytes)

    assert res["audio_analyzed"] is True
    assert res["sample_rate"] == 16000
    assert res["metrics"]["pause_ratio_pct"] is not None
    assert res["metrics"]["pause_ratio_pct"] > 10.0
    assert res["metrics"]["mean_pitch_hz"] is not None
    assert 90.0 <= res["metrics"]["mean_pitch_hz"] <= 200.0
    assert len(res["energy_envelope"]) > 10
    assert 0.0 <= res["confidence_score"] <= 100.0


def test_star_nlp_evaluator_distinguishes_strong_vs_weak():
    strong = (
        "During my summer internship, our search API timed out under load. "
        "I was tasked with reducing p95 latency under 200ms in three days. "
        "I profiled SQL queries, added composite indexes and Redis caching, and shipped automated pytest benchmarks. "
        "As a result, latency dropped by 65% and errors fell to zero."
    )
    weak = "Um I think maybe I kind of worked on the project and tried to fix some stuff."

    q = "Tell me about a challenging bug or technical bottleneck you resolved."
    strong_eval = evaluate_answer(q, strong, question_id="q_beh_1")
    weak_eval = evaluate_answer(q, weak, question_id="q_beh_1")

    assert strong_eval["overall_score"] > weak_eval["overall_score"] + 25.0
    assert strong_eval["star_completeness_count"] >= 3
    assert weak_eval["star_completeness_count"] <= 2


def test_recommender_prioritizes_skill_gaps_and_speech_drill():
    recs = build_recommendations(
        target_role_id="ml_ai_engineer",
        candidate_skills=["python", "pandas"],
        missing_skills=["rag", "docker", "nlp", "recommendation system"],
        recent_turns=[
            {
                "question_id": "q_beh_1",
                "overall_score": 52.0,
                "speech_score": 48.0,
                "star_breakdown": {"situation": {"present": True}, "task": {"present": False}, "action": {"present": True}, "result": {"present": False}},
                "speech_metrics": {"filler_rate_per_min": 6.2},
            }
        ],
    )
    assert len(recs["recommended_questions"]) >= 4
    assert len(recs["recommended_resources"]) >= 3
    top_res_ids = [r["id"] for r in recs["recommended_resources"][:3]]
    assert "res_speech_pacing" in top_res_ids or "res_star_mastery" in top_res_ids
    assert recs["profile_signals"]["speech_coaching_needed"] is True


def test_fastapi_end_to_end_flow():
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        roles_resp = client.get("/api/roles")
        assert roles_resp.status_code == 200
        assert len(roles_resp.json()["roles"]) >= 5

        res_analyze = client.post(
            "/api/resume/analyze",
            data={
                "target_role_id": "backend_engineer",
                "resume_text": (
                    "EXPERIENCE\n- Built REST APIs with FastAPI, PostgreSQL, Redis, and Docker, cutting latency by 40%.\n"
                    "EDUCATION\nB.Tech CS\nSKILLS\nPython, SQL, PostgreSQL, Docker, Redis, Git, Pytest"
                ),
            },
        )
        assert res_analyze.status_code == 200
        assert res_analyze.json()["ats_score"] > 0

        wav_bytes = _synthesize_test_wav(duration_s=3.0)
        eval_resp = client.post(
            "/api/interview/evaluate",
            data={
                "question_text": "Describe a bottleneck you solved.",
                "answer_text": "During my internship I was tasked with fixing slow queries. I added Redis caching and reduced latency by 50%.",
                "question_id": "q_beh_1",
                "category": "behavioral",
                "target_role_id": "backend_engineer",
            },
            files={"audio_file": ("test.wav", wav_bytes, "audio/wav")},
        )
        assert eval_resp.status_code == 200
        payload = eval_resp.json()
        assert payload["speech_analysis"]["audio_analyzed"] is True
        assert payload["coaching"]["executive_feedback"]

        analytics_resp = client.get("/api/analytics")
        assert analytics_resp.status_code == 200
        ana = analytics_resp.json()
        assert ana["total_resumes_analyzed"] == 1
        assert ana["total_answers_practiced"] == 1

        rec_resp = client.get("/api/recommendations?target_role_id=backend_engineer")
        assert rec_resp.status_code == 200
        assert len(rec_resp.json()["recommended_questions"]) > 0
