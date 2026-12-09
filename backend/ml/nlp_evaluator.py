"""NLP Interview Answer Evaluator: STAR classifiers, semantic concept coverage, and coaching feedback."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from backend.data.knowledge_base import ACTION_VERBS, HEDGING_PHRASES, INTERVIEW_QUESTIONS
from backend.ml.train_models import ARTIFACTS_DIR, ensure_models_trained

_QUESTION_BY_ID = {q["id"]: q for q in INTERVIEW_QUESTIONS}


def evaluate_answer(
    question_text: str,
    answer_text: str,
    question_id: str | None = None,
    category: str = "behavioral",
    expected_concepts: list[str] | None = None,
    ideal_outline: str | None = None,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Score a candidate's interview answer across STAR structure, technical relevance, and clarity."""
    out_dir = artifacts_dir or ARTIFACTS_DIR
    ensure_models_trained(out_dir)

    star_bundle = joblib.load(out_dir / "star_models.joblib")
    star_components = star_bundle["components"]
    quality_reg = star_bundle["quality_reg"]

    embedder = joblib.load(out_dir / "skill_embedder.joblib")
    vec = embedder["vectorizer"]
    svd = embedder["svd"]

    q_meta = _QUESTION_BY_ID.get(question_id or "")
    if q_meta:
        category = q_meta.get("category", category)
        expected_concepts = expected_concepts or q_meta.get("expected_concepts", [])
        ideal_outline = ideal_outline or q_meta.get("ideal_outline", "")

    expected_concepts = expected_concepts or []
    ideal_outline = ideal_outline or question_text

    ans = (answer_text or "").strip()
    ans_low = ans.lower()
    words = re.findall(r"\b[a-z']+\b", ans_low)
    word_count = len(words)

    # 1. STAR Component Probabilities & Predicted Quality Score
    star_breakdown: dict[str, dict[str, Any]] = {}
    star_present_count = 0
    for comp, pipe in star_components.items():
        prob_yes = float(pipe.predict_proba([ans])[0][1])
        present = prob_yes >= 0.5
        if present:
            star_present_count += 1
        star_breakdown[comp] = {
            "present": present,
            "confidence_pct": round(prob_yes * 100.0, 1),
        }

    raw_star_quality = float(np.clip(quality_reg.predict([ans])[0], 0.0, 100.0))

    # 2. Semantic Relevance & Concept Coverage
    ref_text = f"{question_text} {' '.join(expected_concepts)} {ideal_outline}"
    ans_tfidf = vec.transform([ans])
    ref_tfidf = vec.transform([ref_text])
    lexical_rel = float(cosine_similarity(ans_tfidf, ref_tfidf)[0, 0])
    semantic_rel = float(np.clip(cosine_similarity(svd.transform(ans_tfidf), svd.transform(ref_tfidf))[0, 0], 0.0, 1.0))

    covered_concepts = [c for c in expected_concepts if re.search(rf"\b{re.escape(c.lower())}\b", ans_low)]
    missed_concepts = [c for c in expected_concepts if c not in covered_concepts]
    concept_coverage = len(covered_concepts) / max(len(expected_concepts), 1) if expected_concepts else semantic_rel

    # 3. Ownership, Metrics & Length Adequacy
    action_hits = [v for v in ACTION_VERBS if re.search(rf"\b{re.escape(v)}\b", ans_low)]
    hedging_hits = [h for h in HEDGING_PHRASES if re.search(rf"\b{re.escape(h)}\b", ans_low)]
    has_metrics = bool(re.search(r"\d+(?:\.\d+)?%|\b\d+(?:\.\d+)?\s*(?:ms|s|x|gb|mb|rps|users|requests)\b", ans_low))
    length_factor = min(1.0, word_count / 65.0)

    # 4. Weighted Composite Score by Question Category
    relevance_score = min(100.0, (concept_coverage * 55.0 + semantic_rel * 30.0 + min(lexical_rel * 2.0, 1.0) * 15.0))
    clarity_score = float(np.clip(72.0 + len(action_hits) * 4.0 + (12.0 if has_metrics else 0.0) - len(hedging_hits) * 7.0, 20.0, 100.0))

    if category == "behavioral":
        overall_score = (raw_star_quality * 0.55 + relevance_score * 0.20 + clarity_score * 0.25) * (0.55 + 0.45 * length_factor)
    else:
        overall_score = (relevance_score * 0.52 + raw_star_quality * 0.25 + clarity_score * 0.23) * (0.55 + 0.45 * length_factor)

    overall_score = round(float(np.clip(overall_score, 0.0, 100.0)), 1)

    strengths: list[str] = []
    improvements: list[str] = []

    if star_present_count >= 3:
        strengths.append(f"Clear structured narrative ({star_present_count}/4 STAR elements detected).")
    else:
        missing_star = [k.title() for k, v in star_breakdown.items() if not v["present"]]
        improvements.append(f"Strengthen STAR completeness by explicitly adding: {', '.join(missing_star)}.")

    if covered_concepts:
        strengths.append(f"Demonstrated key concepts: {', '.join(covered_concepts[:5])}.")
    if missed_concepts:
        improvements.append(f"Consider discussing missing technical anchors: {', '.join(missed_concepts[:4])}.")
    if has_metrics:
        strengths.append("Included concrete, quantified impact metrics.")
    else:
        improvements.append("Add measurable results (e.g., latency %, F1 score, error reduction, or throughput).")
    if hedging_hits:
        improvements.append(f"Replace tentative hedging ({', '.join(hedging_hits[:3])}) with confident ownership verbs.")
    if word_count < 40:
        improvements.append("Answer is quite brief; expand to ~80–150 words with architectural trade-offs and concrete outcomes.")

    return {
        "category": category,
        "overall_score": overall_score,
        "subscores": {
            "star_structure": round(raw_star_quality, 1),
            "technical_relevance": round(relevance_score, 1),
            "clarity_confidence": round(clarity_score, 1),
            "concept_coverage_pct": round(concept_coverage * 100.0, 1),
        },
        "star_breakdown": star_breakdown,
        "star_completeness_count": star_present_count,
        "covered_concepts": covered_concepts,
        "missed_concepts": missed_concepts,
        "word_count": word_count,
        "action_verbs_used": action_hits[:8],
        "hedging_phrases": hedging_hits,
        "has_quantified_metrics": has_metrics,
        "strengths": strengths,
        "improvements": improvements,
        "ideal_outline": ideal_outline,
    }
