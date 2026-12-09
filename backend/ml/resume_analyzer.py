"""NLP Resume Parser, ATS Matcher, Role Classifier, and Bullet Impact Scorer."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from docx import Document
from pypdf import PdfReader
from sklearn.metrics.pairwise import cosine_similarity

from backend.data.knowledge_base import (
    ACTION_VERBS,
    ALL_SKILLS,
    ROLE_PROFILES,
    SKILL_TAXONOMY,
    WEAK_PHRASES,
)
from backend.ml.train_models import ARTIFACTS_DIR, ensure_models_trained

_ROLE_BY_ID = {r["id"]: r for r in ROLE_PROFILES}


def extract_text_from_upload(filename: str, content: bytes) -> str:
    """Extract clean plain text from PDF, DOCX, or TXT/MD resume bytes."""
    ext = Path(filename or "").suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    if ext in {".docx", ".doc"}:
        doc = Document(io.BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)
        return "\n".join(paragraphs).strip()
    return content.decode("utf-8", errors="ignore").strip()


def extract_skills(text: str) -> dict[str, Any]:
    """Extract canonical technical & domain skills grouped by taxonomy category."""
    low = (text or "").lower()
    found_by_category: dict[str, list[str]] = {}
    all_found: set[str] = set()

    for category, skills in SKILL_TAXONOMY.items():
        hits: list[str] = []
        for skill in skills:
            escaped = re.escape(skill)
            pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
            if re.search(pattern, low):
                hits.append(skill)
                all_found.add(skill)
        if hits:
            found_by_category[category] = sorted(hits)

    # Normalize common aliases so matching is fair
    alias_map = {
        "sklearn": "scikit-learn",
        "nextjs": "next.js",
        "nodejs": "node.js",
        "tailwindcss": "tailwind",
        "golang": "go",
        "natural language processing": "nlp",
        "generative ai": "genai",
        "object-oriented programming": "oop",
        "exploratory data analysis": "eda",
        "restful": "rest api",
    }
    normalized = {alias_map.get(s, s) for s in all_found}
    return {
        "skills": sorted(normalized),
        "by_category": found_by_category,
        "count": len(normalized),
    }


def _analyze_bullets_and_sections(text: str) -> dict[str, Any]:
    """Evaluate resume structure, action verbs, quantified impact, and weak phrasing."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    low = (text or "").lower()

    sections_present = {
        "education": bool(re.search(r"\b(education|university|b\.?tech|b\.?s\.?|bachelor|master|gpa)\b", low)),
        "experience": bool(re.search(r"\b(experience|internship|intern|employment|work history)\b", low)),
        "projects": bool(re.search(r"\b(projects?|capstone|portfolio)\b", low)),
        "skills": bool(re.search(r"\b(skills|technologies|tech stack|tools)\b", low)),
    }
    links_present = {
        "email": bool(re.search(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", low)),
        "github": "github" in low,
        "linkedin": "linkedin" in low,
    }

    bullet_lines = [
        ln.lstrip("-•*▪● ").strip()
        for ln in lines
        if re.match(r"^[-•*▪●]\s+", ln) or (len(ln.split()) >= 7 and not ln.endswith(":"))
    ]
    bullet_lines = [b for b in bullet_lines if len(b.split()) >= 5][:30]

    strong_bullets: list[str] = []
    weak_bullets: list[dict[str, str]] = []
    quantified_count = 0
    action_verb_count = 0

    metric_pattern = re.compile(r"\d+(?:\.\d+)?%|\b\d+(?:\.\d+)?\s*(?:ms|s|x|gb|mb|kb|k|m|users|requests|rps)\b|\$\d+", re.I)

    for bullet in bullet_lines:
        b_low = bullet.lower()
        first_word = re.findall(r"^[a-z]+", b_low)
        starts_with_action = bool(first_word and first_word[0] in ACTION_VERBS)
        has_any_action = starts_with_action or any(
            re.search(rf"\b{re.escape(v)}\b", b_low) for v in ACTION_VERBS
        )
        has_metric = bool(metric_pattern.search(bullet))
        weak_hit = next((wp for wp in WEAK_PHRASES if wp in b_low), None)

        if has_any_action:
            action_verb_count += 1
        if has_metric:
            quantified_count += 1

        if weak_hit or (not has_metric and not starts_with_action):
            reason = (
                f"Uses passive phrase '{weak_hit}'"
                if weak_hit
                else "Missing quantified outcome (% / latency / scale) or strong opening action verb"
            )
            weak_bullets.append({
                "original": bullet,
                "issue": reason,
                "suggested_rewrite": _heuristic_xyz_rewrite(bullet),
            })
        elif has_any_action and has_metric:
            strong_bullets.append(bullet)

    total_b = max(len(bullet_lines), 1)
    action_ratio = action_verb_count / total_b
    quant_ratio = quantified_count / total_b
    section_score = (sum(sections_present.values()) / 4.0) * 100.0
    impact_score = min(100.0, (action_ratio * 55.0 + quant_ratio * 45.0))

    return {
        "word_count": len(re.findall(r"\b\w+\b", text or "")),
        "sections_present": sections_present,
        "links_present": links_present,
        "bullet_count": len(bullet_lines),
        "action_verb_count": action_verb_count,
        "quantified_bullet_count": quantified_count,
        "action_verb_ratio": round(action_ratio, 3),
        "quantified_ratio": round(quant_ratio, 3),
        "section_score": round(section_score, 1),
        "impact_score": round(impact_score, 1),
        "strong_bullets": strong_bullets[:5],
        "improvement_bullets": weak_bullets[:5],
    }


def _heuristic_xyz_rewrite(bullet: str) -> str:
    """Apply Google's XYZ formula offline when GenAI is not configured."""
    cleaned = bullet.strip().rstrip(".")
    for wp in WEAK_PHRASES:
        cleaned = re.sub(rf"^{re.escape(wp)}\s*", "", cleaned, flags=re.I)
    if cleaned:
        cleaned = cleaned[0].lower() + cleaned[1:]
    return f"Engineered and {cleaned}, reducing latency/manual effort by [X%] across [N] users/requests."


def analyze_resume(
    resume_text: str,
    target_role_id: str = "ml_ai_engineer",
    job_description: str = "",
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full NLP + ML resume evaluation, ATS keyword match, and role prediction."""
    out_dir = artifacts_dir or ARTIFACTS_DIR
    ensure_models_trained(out_dir)

    role_profile = _ROLE_BY_ID.get(target_role_id, ROLE_PROFILES[0])
    jd_text = (job_description or "").strip() or role_profile["sample_jd"]

    resume_clf = joblib.load(out_dir / "resume_role_clf.joblib")
    embedder = joblib.load(out_dir / "skill_embedder.joblib")
    vec = embedder["vectorizer"]
    svd = embedder["svd"]

    # 1. ML Role Prediction
    probs = resume_clf.predict_proba([resume_text])[0]
    classes = list(resume_clf.classes_)
    role_predictions = sorted(
        [
            {
                "role_id": cid,
                "role_title": _ROLE_BY_ID[cid]["title"] if cid in _ROLE_BY_ID else cid,
                "probability": round(float(p) * 100.0, 1),
            }
            for cid, p in zip(classes, probs)
        ],
        key=lambda x: x["probability"],
        reverse=True,
    )

    # 2. Skill Extraction & JD Gap Analysis
    res_skills_info = extract_skills(resume_text)
    jd_skills_info = extract_skills(jd_text)

    res_skill_set = set(res_skills_info["skills"])
    jd_skill_set = set(jd_skills_info["skills"]) | set(role_profile["core_skills"])

    matched_skills = sorted(res_skill_set & jd_skill_set)
    missing_core_skills = sorted(set(role_profile["core_skills"]) - res_skill_set)
    missing_jd_skills = sorted(jd_skill_set - res_skill_set)
    extra_bonus_skills = sorted(res_skill_set & set(role_profile["bonus_skills"]))

    skill_coverage = len(matched_skills) / max(len(jd_skill_set), 1)

    # 3. Lexical TF-IDF + Latent SVD Semantic Similarity
    res_tfidf = vec.transform([resume_text])
    jd_tfidf = vec.transform([jd_text])
    lexical_sim = float(cosine_similarity(res_tfidf, jd_tfidf)[0, 0])

    res_svd = svd.transform(res_tfidf)
    jd_svd = svd.transform(jd_tfidf)
    semantic_sim = float(np.clip(cosine_similarity(res_svd, jd_svd)[0, 0], 0.0, 1.0))

    # 4. Bullet Quality & Structure
    bullet_audit = _analyze_bullets_and_sections(resume_text)

    # 5. Composite ATS Readiness Score (0-100)
    ats_score = (
        skill_coverage * 42.0
        + semantic_sim * 20.0
        + min(lexical_sim * 1.6, 1.0) * 13.0
        + (bullet_audit["impact_score"] / 100.0) * 15.0
        + (bullet_audit["section_score"] / 100.0) * 10.0
    )
    ats_score = round(float(np.clip(ats_score, 0.0, 100.0)), 1)

    recommendations: list[str] = []
    if missing_core_skills:
        recommendations.append(
            f"Add projects or experience demonstrating core {role_profile['title']} skills: {', '.join(missing_core_skills[:5])}."
        )
    if bullet_audit["quantified_ratio"] < 0.45:
        recommendations.append(
            "Quantify more resume bullets with concrete metrics (e.g., latency reduction %, accuracy/F1 gain, throughput, or users served)."
        )
    if bullet_audit["action_verb_ratio"] < 0.6:
        recommendations.append(
            "Start bullets with strong engineering verbs like 'Architected', 'Engineered', 'Optimized', or 'Automated'."
        )
    if not bullet_audit["links_present"]["github"]:
        recommendations.append("Include a clickable GitHub portfolio link showcasing reproducible ML/web projects.")

    return {
        "target_role": {"id": role_profile["id"], "title": role_profile["title"]},
        "ats_score": ats_score,
        "score_breakdown": {
            "skill_match_pct": round(skill_coverage * 100.0, 1),
            "semantic_similarity_pct": round(semantic_sim * 100.0, 1),
            "lexical_ats_pct": round(min(lexical_sim * 1.6, 1.0) * 100.0, 1),
            "bullet_impact_pct": bullet_audit["impact_score"],
            "structure_pct": bullet_audit["section_score"],
        },
        "predicted_roles": role_predictions,
        "extracted_skills": res_skills_info,
        "matched_skills": matched_skills,
        "missing_skills": missing_jd_skills,
        "missing_core_skills": missing_core_skills,
        "bonus_skills_present": extra_bonus_skills,
        "audit": bullet_audit,
        "recommendations": recommendations,
    }
