"""Optional GenAI Coaching Layer (Gemini / OpenAI) with deterministic NLP fallback.

When GEMINI_API_KEY or OPENAI_API_KEY is supplied (via env or runtime request),
calls the LLM API for personalized question generation, follow-ups, and rewrites.
If no key is configured or an external call fails, falls back cleanly to local
NLP/template intelligence so the platform works 100% offline.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import requests


def _extract_json_block(text: str) -> dict[str, Any] | None:
    """Parse JSON object from LLM text response even if wrapped in markdown fences."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.S)
    if fence:
        cleaned = fence.group(1)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _call_llm(prompt: str, api_key: str | None = None, provider: str = "auto") -> tuple[str | None, str]:
    """Call Gemini or OpenAI REST API if configured. Returns (text_or_none, provider_used)."""
    gemini_key = api_key if provider == "gemini" else os.getenv("GEMINI_API_KEY", "")
    openai_key = api_key if provider == "openai" else os.getenv("OPENAI_API_KEY", "")
    if provider == "auto" and api_key:
        if api_key.startswith("AIza"):
            gemini_key = api_key
        else:
            openai_key = api_key

    if gemini_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_key}"
            resp = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=12,
            )
            if resp.ok:
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                return text, "gemini"
        except Exception:
            pass

    if openai_key:
        try:
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.4,
                },
                timeout=12,
            )
            if resp.ok:
                data = resp.json()
                text = data["choices"][0]["message"]["content"]
                return text, "openai"
        except Exception:
            pass

    return None, "local-nlp"


def generate_genai_coaching(
    question_text: str,
    answer_text: str,
    nlp_eval: dict[str, Any],
    speech_eval: dict[str, Any],
    target_role: str = "ML / AI Engineer",
    api_key: str | None = None,
    provider: str = "auto",
) -> dict[str, Any]:
    """Produce concise coaching critique, an upgraded STAR/technical rewrite, and a follow-up question."""
    prompt = (
        f"You are an expert technical interviewer coaching a candidate for '{target_role}'.\n"
        f"Question: {question_text}\n"
        f"Candidate Answer: {answer_text}\n"
        f"NLP Evaluation Summary: score={nlp_eval['overall_score']}/100, "
        f"missed_concepts={nlp_eval['missed_concepts']}, improvements={nlp_eval['improvements']}.\n"
        f"Speech Delivery: tier={speech_eval['delivery_tier']}, wpm={speech_eval['metrics']['wpm']}, "
        f"fillers={speech_eval['metrics']['filler_count']}.\n\n"
        "Return valid JSON only with keys:\n"
        '- "executive_feedback": 2-3 crisp sentences of actionable coaching\n'
        '- "rewritten_answer": a stronger 4-5 sentence STAR/technical version preserving the candidate\'s facts\n'
        '- "follow_up_question": 1 realistic probing follow-up question an interviewer would ask next\n'
    )

    llm_raw, used_provider = _call_llm(prompt, api_key=api_key, provider=provider)
    if llm_raw:
        parsed = _extract_json_block(llm_raw)
        if parsed and all(k in parsed for k in ("executive_feedback", "rewritten_answer", "follow_up_question")):
            parsed["provider"] = used_provider
            return parsed

    # Deterministic Local NLP Coaching Synthesis
    missed = nlp_eval.get("missed_concepts", [])
    missing_star = [k.title() for k, v in nlp_eval.get("star_breakdown", {}).items() if not v.get("present")]
    wpm = speech_eval.get("metrics", {}).get("wpm") or 0
    fillers = speech_eval.get("metrics", {}).get("filler_count") or 0

    feedback_parts = [
        f"Your answer scored {nlp_eval['overall_score']}/100 on content and {speech_eval['confidence_score']}/100 on delivery ({speech_eval['delivery_tier']})."
    ]
    if missing_star:
        feedback_parts.append(f"Clarify the {' and '.join(missing_star)} section(s) so the interviewer sees full ownership and measurable impact.")
    if missed:
        feedback_parts.append(f"Weave in high-signal terms like {', '.join(missed[:3])} to demonstrate deeper engineering rigor.")
    if fillers > 2 or (wpm and wpm > 170):
        feedback_parts.append("Slow down slightly after transitions and swap filler words for brief silent pauses.")

    follow_up = (
        f"You mentioned {', '.join(nlp_eval['covered_concepts'][:2])} — what trade-offs or failure modes would you monitor if traffic scaled 10x?"
        if nlp_eval.get("covered_concepts")
        else "What concrete metric changed as a result of your work, and what would you do differently next time?"
    )

    core_snippet = (answer_text or "").strip().rstrip(".")
    if len(core_snippet) > 220:
        core_snippet = core_snippet[:217] + "..."
    rewrite = (
        f"[Situation & Task] While working on {target_role} systems, I needed to resolve a key bottleneck reliably under deadline. "
        f"[Action] Building on what you shared ({core_snippet}), I systematically profiled the root cause, applied "
        f"{', '.join(missed[:2]) if missed else 'clean modular architecture and validation'}, and verified edge cases. "
        f"[Result] As a result, system performance and accuracy improved measurably by [X%] with zero regressions."
    )

    return {
        "provider": "local-nlp",
        "executive_feedback": " ".join(feedback_parts),
        "rewritten_answer": rewrite,
        "follow_up_question": follow_up,
    }


def generate_tailored_questions(
    resume_text: str,
    target_role_title: str,
    missing_skills: list[str],
    api_key: str | None = None,
    provider: str = "auto",
) -> dict[str, Any]:
    """Generate resume-aware custom interview questions (GenAI or local skill-gap fallback)."""
    if resume_text.strip():
        prompt = (
            f"Generate 3 tailored interview questions for a '{target_role_title}' candidate based on this resume excerpt:\n"
            f"{resume_text[:1400]}\n"
            f"Target skill gaps to probe: {', '.join(missing_skills[:5])}.\n"
            'Return JSON only: {"questions": [{"category": "technical|behavioral|system_design", "difficulty": "easy|medium|hard", "question": "...", "expected_concepts": ["..."]}]}'
        )
        llm_raw, used_provider = _call_llm(prompt, api_key=api_key, provider=provider)
        if llm_raw:
            parsed = _extract_json_block(llm_raw)
            if parsed and isinstance(parsed.get("questions"), list) and parsed["questions"]:
                return {"provider": used_provider, "questions": parsed["questions"][:4]}

    gaps = missing_skills[:3] or ["scalability", "testing", "trade-offs"]
    questions = [
        {
            "category": "technical",
            "difficulty": "medium",
            "question": f"Walking through your top resume project for {target_role_title}, how would you integrate {gaps[0]} and measure its impact?",
            "expected_concepts": [gaps[0], "latency", "evaluation", "trade-off", "architecture"],
        },
        {
            "category": "behavioral",
            "difficulty": "medium",
            "question": "Describe a technical risk or production bug in one of your listed projects and how you systematically resolved it.",
            "expected_concepts": ["situation", "task", "action", "result", "root cause", "metrics"],
        },
        {
            "category": "system_design",
            "difficulty": "hard",
            "question": f"How would you design a fault-tolerant service for {target_role_title} that incorporates {gaps[min(1, len(gaps)-1)]} under high concurrency?",
            "expected_concepts": ["caching", "queue", "monitoring", "bottleneck", "reliability"],
        },
    ]
    return {"provider": "local-nlp", "questions": questions}
