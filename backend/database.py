"""SQLite persistence layer for Resume Analyses, Interview Sessions, and Progress Analytics."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "artifacts" / "coach.db"


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS resume_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT,
                target_role_id TEXT NOT NULL,
                ats_score REAL NOT NULL,
                skills_json TEXT NOT NULL,
                missing_skills_json TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS interview_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                target_role_id TEXT NOT NULL,
                question_id TEXT,
                question_text TEXT NOT NULL,
                category TEXT NOT NULL,
                answer_text TEXT NOT NULL,
                overall_score REAL NOT NULL,
                speech_score REAL NOT NULL,
                delivery_tier TEXT NOT NULL,
                star_json TEXT NOT NULL,
                speech_metrics_json TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            """
        )


def save_resume_analysis(filename: str, result: dict[str, Any], db_path: Path | None = None) -> int:
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO resume_analyses
            (created_at, filename, target_role_id, ats_score, skills_json, missing_skills_json, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                filename,
                result["target_role"]["id"],
                float(result["ats_score"]),
                json.dumps(result["extracted_skills"]["skills"]),
                json.dumps(result["missing_skills"]),
                json.dumps(result),
            ),
        )
        return int(cur.lastrowid)


def save_interview_turn(
    target_role_id: str,
    question_id: str | None,
    question_text: str,
    category: str,
    answer_text: str,
    nlp_eval: dict[str, Any],
    speech_eval: dict[str, Any],
    coaching: dict[str, Any],
    db_path: Path | None = None,
) -> int:
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    payload = {
        "nlp_evaluation": nlp_eval,
        "speech_analysis": speech_eval,
        "coaching": coaching,
    }
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO interview_turns
            (created_at, target_role_id, question_id, question_text, category, answer_text,
             overall_score, speech_score, delivery_tier, star_json, speech_metrics_json, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                target_role_id,
                question_id,
                question_text,
                category,
                answer_text,
                float(nlp_eval["overall_score"]),
                float(speech_eval["confidence_score"]),
                str(speech_eval["delivery_tier"]),
                json.dumps(nlp_eval["star_breakdown"]),
                json.dumps(speech_eval["metrics"]),
                json.dumps(payload),
            ),
        )
        return int(cur.lastrowid)


def get_analytics_summary(db_path: Path | None = None) -> dict[str, Any]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        res_rows = conn.execute(
            "SELECT id, created_at, filename, target_role_id, ats_score, skills_json, missing_skills_json FROM resume_analyses ORDER BY id DESC LIMIT 20"
        ).fetchall()
        turn_rows = conn.execute(
            "SELECT id, created_at, target_role_id, question_id, question_text, category, overall_score, speech_score, delivery_tier, star_json, speech_metrics_json FROM interview_turns ORDER BY id DESC LIMIT 30"
        ).fetchall()

    resumes = [
        {
            "id": r["id"],
            "created_at": r["created_at"],
            "filename": r["filename"],
            "target_role_id": r["target_role_id"],
            "ats_score": r["ats_score"],
            "skills": json.loads(r["skills_json"]),
            "missing_skills": json.loads(r["missing_skills_json"]),
        }
        for r in res_rows
    ]
    turns = [
        {
            "id": t["id"],
            "created_at": t["created_at"],
            "target_role_id": t["target_role_id"],
            "question_id": t["question_id"],
            "question_text": t["question_text"],
            "category": t["category"],
            "overall_score": t["overall_score"],
            "speech_score": t["speech_score"],
            "delivery_tier": t["delivery_tier"],
            "star_breakdown": json.loads(t["star_json"]),
            "speech_metrics": json.loads(t["speech_metrics_json"]),
        }
        for t in turn_rows
    ]

    latest_ats = resumes[0]["ats_score"] if resumes else None
    avg_answer = round(sum(t["overall_score"] for t in turns) / len(turns), 1) if turns else None
    avg_speech = round(sum(t["speech_score"] for t in turns) / len(turns), 1) if turns else None

    if latest_ats is not None and avg_answer is not None and avg_speech is not None:
        readiness = round(latest_ats * 0.4 + avg_answer * 0.35 + avg_speech * 0.25, 1)
    elif latest_ats is not None:
        readiness = latest_ats
    elif avg_answer is not None:
        readiness = round(avg_answer * 0.6 + (avg_speech or avg_answer) * 0.4, 1)
    else:
        readiness = 0.0

    return {
        "readiness_score": readiness,
        "latest_ats_score": latest_ats,
        "avg_interview_score": avg_answer,
        "avg_speech_score": avg_speech,
        "total_resumes_analyzed": len(resumes),
        "total_answers_practiced": len(turns),
        "latest_skills": resumes[0]["skills"] if resumes else [],
        "latest_missing_skills": resumes[0]["missing_skills"] if resumes else [],
        "recent_resumes": resumes,
        "recent_turns": turns,
    }
