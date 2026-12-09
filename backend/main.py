"""FastAPI Application for the AI Interview Coach + Resume Analyzer Platform."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.data.knowledge_base import INTERVIEW_QUESTIONS, ROLE_PROFILES
from backend.database import (
    get_analytics_summary,
    init_db,
    save_interview_turn,
    save_resume_analysis,
)
from backend.ml.genai_coach import generate_genai_coaching, generate_tailored_questions
from backend.ml.nlp_evaluator import evaluate_answer
from backend.ml.recommender import build_recommendations
from backend.ml.resume_analyzer import analyze_resume, extract_text_from_upload
from backend.ml.speech_analyzer import analyze_speech
from backend.ml.train_models import ensure_models_trained, train_all_models


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_models_trained()
    init_db()
    yield


app = FastAPI(
    title="AI Interview Coach + Resume Analyzer API",
    description="NLP, Acoustic Speech DSP, Hybrid Recommendation Systems, and GenAI Coaching Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TailoredQuestionsRequest(BaseModel):
    resume_text: str = ""
    target_role_id: str = "ml_ai_engineer"
    missing_skills: list[str] = []
    api_key: str | None = None
    provider: str = "auto"


@app.get("/api/health")
def health() -> dict[str, Any]:
    metrics = ensure_models_trained()
    return {"status": "ok", "models_trained_at": metrics.get("trained_at")}


@app.get("/api/roles")
def list_roles() -> dict[str, Any]:
    return {"roles": ROLE_PROFILES}


@app.get("/api/questions")
def list_questions(role: str | None = None, category: str | None = None) -> dict[str, Any]:
    items = INTERVIEW_QUESTIONS
    if role:
        items = [q for q in items if q["role"] in {role, "general"}]
    if category:
        items = [q for q in items if q["category"] == category]
    return {"questions": items}


@app.get("/api/models/metrics")
def get_model_metrics() -> dict[str, Any]:
    return ensure_models_trained()


@app.post("/api/models/retrain")
def retrain_models() -> dict[str, Any]:
    return train_all_models()


@app.post("/api/resume/analyze")
async def analyze_resume_endpoint(
    target_role_id: str = Form("ml_ai_engineer"),
    job_description: str = Form(""),
    resume_text: str = Form(""),
    file: UploadFile | None = File(None),
) -> dict[str, Any]:
    extracted = resume_text.strip()
    filename = "pasted_resume.txt"

    if file is not None and file.filename:
        raw_bytes = await file.read()
        if raw_bytes:
            filename = file.filename
            try:
                parsed = extract_text_from_upload(file.filename, raw_bytes)
                if parsed:
                    extracted = parsed
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Failed to parse uploaded file: {exc}") from exc

    if len(extracted) < 20:
        raise HTTPException(status_code=400, detail="Please upload a valid PDF/DOCX/TXT resume or paste at least 20 characters of resume text.")

    result = analyze_resume(
        resume_text=extracted,
        target_role_id=target_role_id,
        job_description=job_description,
    )
    analysis_id = save_resume_analysis(filename=filename, result=result)
    result["analysis_id"] = analysis_id
    result["extracted_text_preview"] = extracted[:800]
    return result


@app.post("/api/interview/generate-questions")
def generate_questions_endpoint(req: TailoredQuestionsRequest) -> dict[str, Any]:
    role_title = next((r["title"] for r in ROLE_PROFILES if r["id"] == req.target_role_id), req.target_role_id)
    return generate_tailored_questions(
        resume_text=req.resume_text,
        target_role_title=role_title,
        missing_skills=req.missing_skills,
        api_key=req.api_key,
        provider=req.provider,
    )


@app.post("/api/interview/evaluate")
async def evaluate_interview_endpoint(
    question_text: str = Form(...),
    answer_text: str = Form(""),
    question_id: str = Form(""),
    category: str = Form("behavioral"),
    target_role_id: str = Form("ml_ai_engineer"),
    duration_seconds: float | None = Form(None),
    api_key: str | None = Form(None),
    provider: str = Form("auto"),
    audio_file: UploadFile | None = File(None),
) -> dict[str, Any]:
    audio_bytes: bytes | None = None
    if audio_file is not None and audio_file.filename:
        audio_bytes = await audio_file.read()
        if not audio_bytes:
            audio_bytes = None

    cleaned_answer = answer_text.strip()
    if not cleaned_answer and not audio_bytes:
        raise HTTPException(status_code=400, detail="Provide either a typed/transcribed answer or a WAV audio recording.")

    if not cleaned_answer and audio_bytes:
        cleaned_answer = "(Audio response submitted without live speech transcript; acoustic prosody evaluated directly from waveform.)"

    nlp_eval = evaluate_answer(
        question_text=question_text,
        answer_text=cleaned_answer,
        question_id=question_id or None,
        category=category,
    )

    try:
        speech_eval = analyze_speech(
            transcript=cleaned_answer,
            audio_bytes=audio_bytes,
            duration_seconds=duration_seconds,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    role_title = next((r["title"] for r in ROLE_PROFILES if r["id"] == target_role_id), target_role_id)
    coaching = generate_genai_coaching(
        question_text=question_text,
        answer_text=cleaned_answer,
        nlp_eval=nlp_eval,
        speech_eval=speech_eval,
        target_role=role_title,
        api_key=api_key,
        provider=provider,
    )

    turn_id = save_interview_turn(
        target_role_id=target_role_id,
        question_id=question_id or None,
        question_text=question_text,
        category=nlp_eval["category"],
        answer_text=cleaned_answer,
        nlp_eval=nlp_eval,
        speech_eval=speech_eval,
        coaching=coaching,
    )

    return {
        "turn_id": turn_id,
        "nlp_evaluation": nlp_eval,
        "speech_analysis": speech_eval,
        "coaching": coaching,
    }


@app.get("/api/recommendations")
def get_recommendations(target_role_id: str = Query("ml_ai_engineer")) -> dict[str, Any]:
    summary = get_analytics_summary()
    return build_recommendations(
        target_role_id=target_role_id,
        candidate_skills=summary["latest_skills"],
        missing_skills=summary["latest_missing_skills"],
        recent_turns=summary["recent_turns"],
    )


@app.get("/api/analytics")
def get_analytics() -> dict[str, Any]:
    return get_analytics_summary()
