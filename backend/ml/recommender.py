"""Hybrid Recommendation Engine (Skill-Gap + Latent SVD + Performance Adaptive Ranking).

Combines:
1. Content-Based Latent Skill Similarity (TF-IDF + TruncatedSVD cosine similarity)
2. Explicit Skill-Gap & Competency Targeting (Resume missing skills + Interview weak areas)
3. Explainable Ranking Reasons for Questions, Learning Drills, and Best-Fit Job Roles
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from backend.data.knowledge_base import INTERVIEW_QUESTIONS, LEARNING_RESOURCES, ROLE_PROFILES
from backend.ml.train_models import ARTIFACTS_DIR, ensure_models_trained


def build_recommendations(
    target_role_id: str = "ml_ai_engineer",
    candidate_skills: list[str] | None = None,
    missing_skills: list[str] | None = None,
    recent_turns: list[dict[str, Any]] | None = None,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate personalized practice questions, learning drills, and best-fit role matches."""
    out_dir = artifacts_dir or ARTIFACTS_DIR
    ensure_models_trained(out_dir)

    embedder = joblib.load(out_dir / "skill_embedder.joblib")
    vec = embedder["vectorizer"]
    svd = embedder["svd"]

    cand_skills = {s.lower() for s in (candidate_skills or [])}
    gap_skills = {s.lower() for s in (missing_skills or [])}
    turns = recent_turns or []

    # Aggregate historical interview weaknesses
    weak_star_dims: set[str] = set()
    low_speech = False
    high_fillers = False
    practiced_q_ids: set[str] = set()
    avg_answer_score = 70.0

    if turns:
        scores = [float(t.get("overall_score", 70.0)) for t in turns]
        avg_answer_score = float(np.mean(scores))
        for t in turns:
            if t.get("question_id"):
                practiced_q_ids.add(str(t["question_id"]))
            star = t.get("star_breakdown") or {}
            for comp, info in star.items():
                if isinstance(info, dict) and not info.get("present", True):
                    weak_star_dims.add(comp)
            sp = t.get("speech_metrics") or {}
            if t.get("speech_score", 100) < 68:
                low_speech = True
            if (sp.get("filler_rate_per_min") or 0) > 3.5:
                high_fillers = True

    # Build candidate query profile for Latent SVD similarity
    profile_terms = list(cand_skills) + list(gap_skills) + [target_role_id.replace("_", " ")]
    if weak_star_dims:
        profile_terms.extend(["star", "behavioral"] + list(weak_star_dims))
    if low_speech or high_fillers:
        profile_terms.extend(["speech", "pacing", "filler words"])
    profile_doc = " ".join(profile_terms) if profile_terms else target_role_id.replace("_", " ")
    profile_vec = svd.transform(vec.transform([profile_doc]))

    # 1. Rank Recommended Practice Questions
    q_recs: list[dict[str, Any]] = []
    desired_diff = "hard" if avg_answer_score >= 82 else ("medium" if avg_answer_score >= 60 else "easy")

    for q in INTERVIEW_QUESTIONS:
        q_doc = f"{q['category']} {q['question']} {' '.join(q['expected_concepts'])} {q['ideal_outline']}"
        q_vec = svd.transform(vec.transform([q_doc]))
        latent_sim = float(np.clip(cosine_similarity(profile_vec, q_vec)[0, 0], 0.0, 1.0))

        role_match = 1.0 if q["role"] == target_role_id else (0.6 if q["role"] == "general" else 0.2)
        concept_overlap = len(gap_skills & {c.lower() for c in q["expected_concepts"]}) / max(len(q["expected_concepts"]), 1)
        behavioral_boost = 0.22 if (weak_star_dims and q["category"] == "behavioral") else 0.0
        diff_boost = 0.12 if q["difficulty"] == desired_diff else 0.0
        novelty_boost = 0.15 if q["id"] not in practiced_q_ids else -0.25

        score = (
            latent_sim * 0.35
            + role_match * 0.30
            + concept_overlap * 0.20
            + behavioral_boost
            + diff_boost
            + novelty_boost
        )
        reasons: list[str] = []
        if q["role"] == target_role_id:
            reasons.append("Directly targets your selected role")
        if weak_star_dims and q["category"] == "behavioral":
            reasons.append(f"Builds missing STAR elements ({', '.join(sorted(weak_star_dims))})")
        if concept_overlap > 0:
            reasons.append("Probes skills missing from your resume")
        if q["id"] not in practiced_q_ids:
            reasons.append(f"Adaptive {q['difficulty']} difficulty")

        q_recs.append({
            **q,
            "recommendation_score": round(float(np.clip(score * 100.0, 5.0, 99.0)), 1),
            "reason": " • ".join(reasons) if reasons else "High semantic alignment with your skill profile",
        })

    q_recs.sort(key=lambda x: x["recommendation_score"], reverse=True)

    # 2. Rank Learning Resources & Drills
    res_recs: list[dict[str, Any]] = []
    for res in LEARNING_RESOURCES:
        res_doc = f"{res['title']} {res['type']} {' '.join(res['skills'])} {res['summary']}"
        res_vec = svd.transform(vec.transform([res_doc]))
        latent_sim = float(np.clip(cosine_similarity(profile_vec, res_vec)[0, 0], 0.0, 1.0))
        res_skills = {s.lower() for s in res["skills"]}

        gap_hits = sorted(gap_skills & res_skills)
        boost = 0.0
        reasons = []
        if gap_hits:
            boost += 0.32
            reasons.append(f"Closes skill gap: {', '.join(gap_hits[:3])}")
        if (low_speech or high_fillers) and "speech" in res_skills:
            boost += 0.40
            reasons.append("Recommended from your recent vocal pacing/filler metrics")
        if weak_star_dims and "star" in res_skills:
            boost += 0.35
            reasons.append(f"Targets weak STAR components ({', '.join(sorted(weak_star_dims))})")
        if not cand_skills and "resume" in res_skills:
            boost += 0.20
            reasons.append("High-ROI resume optimization drill")

        total_score = latent_sim * 0.45 + boost + 0.15
        res_recs.append({
            **res,
            "recommendation_score": round(float(np.clip(total_score * 100.0, 10.0, 99.0)), 1),
            "reason": " • ".join(reasons) if reasons else "Matches your target role competency graph",
        })

    res_recs.sort(key=lambda x: x["recommendation_score"], reverse=True)

    # 3. Rank Best-Fit Job Roles
    role_recs: list[dict[str, Any]] = []
    for role in ROLE_PROFILES:
        core = set(role["core_skills"])
        bonus = set(role["bonus_skills"])
        matched_core = sorted(cand_skills & core)
        matched_bonus = sorted(cand_skills & bonus)
        missing_core = sorted(core - cand_skills)

        if cand_skills:
            fit_pct = (len(matched_core) / max(len(core), 1)) * 80.0 + (len(matched_bonus) / max(len(bonus), 1)) * 20.0
        else:
            fit_pct = 50.0 if role["id"] == target_role_id else 25.0

        role_recs.append({
            "role_id": role["id"],
            "title": role["title"],
            "level": role["level"],
            "fit_score": round(float(np.clip(fit_pct, 0.0, 100.0)), 1),
            "matched_core_skills": matched_core,
            "missing_core_skills": missing_core[:6],
        })

    role_recs.sort(key=lambda x: x["fit_score"], reverse=True)

    return {
        "target_role_id": target_role_id,
        "recommended_questions": q_recs[:6],
        "recommended_resources": res_recs[:5],
        "recommended_roles": role_recs,
        "profile_signals": {
            "known_skills_count": len(cand_skills),
            "skill_gaps_count": len(gap_skills),
            "weak_star_dimensions": sorted(weak_star_dims),
            "speech_coaching_needed": low_speech or high_fillers,
            "adaptive_difficulty": desired_diff,
        },
    }
