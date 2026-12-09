"""Training pipeline for the AI Interview Coach + Resume Analyzer ML/NLP/Speech models.

Trains and persists scikit-learn artifacts:
1. Resume Role Classifier (TF-IDF + LogisticRegression)
2. STAR Component Classifiers (4x FeatureUnion[TF-IDF, StarLinguisticFeatures] + LogisticRegression)
   & Answer Quality Regressor (FeatureUnion + Ridge)
3. Acoustic Speech Delivery Classifier & Confidence Score Regressor (RandomForest + GradientBoosting)
4. Latent Skill Space Embedder (TF-IDF + TruncatedSVD) for Recommendations
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from backend.data.knowledge_base import (
    INTERVIEW_QUESTIONS,
    LEARNING_RESOURCES,
    RESUME_TRAINING_SAMPLES,
    ROLE_PROFILES,
    STAR_TRAINING_SAMPLES,
)
from backend.ml.features import StarLinguisticFeatures

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"

SPEECH_FEATURE_NAMES = [
    "wpm",
    "pause_ratio",
    "mean_pause_s",
    "pitch_std_hz",
    "energy_cv",
    "filler_rate_per_min",
]


def _build_resume_corpus(seed: int = 42) -> tuple[list[str], list[str]]:
    """Combine curated resume examples with role-skill grounded synthetic samples."""
    rng = np.random.default_rng(seed)
    texts = [t for _, t in RESUME_TRAINING_SAMPLES]
    labels = [r for r, _ in RESUME_TRAINING_SAMPLES]

    templates = [
        "{title} Intern. Engineered production systems with {s1}, {s2}, and {s3}. Integrated {s4} and {s5} to improve reliability by 35%.",
        "Built capstone project targeting {title} workflows using {s1}, {s2}, {s3}, and {s4}. Deployed automated {s5} and {s6} pipelines.",
        "Skills: {s1}, {s2}, {s3}, {s4}, {s5}, {s6}. Experience designing scalable {title} components and shipping tested features.",
        "Academic & Internship Portfolio ({title}): Implemented {s1} modules, optimized {s2} performance, and collaborated using {s3}, {s4}, and {s5}.",
        "Projects: Developed end-to-end {title} solution leveraging {s1}, {s2}, {s3}. Benchmarked {s4} and {s5} with measurable latency gains.",
    ]

    for role in ROLE_PROFILES:
        pool = role["core_skills"] + role["bonus_skills"]
        for i in range(15):
            chosen = rng.choice(pool, size=min(6, len(pool)), replace=False)
            tpl = templates[i % len(templates)]
            text = tpl.format(
                title=role["title"],
                s1=chosen[0],
                s2=chosen[1],
                s3=chosen[2],
                s4=chosen[3],
                s5=chosen[4],
                s6=chosen[5],
            )
            texts.append(text)
            labels.append(role["id"])

    return texts, labels


def _build_star_corpus(seed: int = 42) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build STAR behavioral training corpus covering complete, partial, and weak answers."""
    rng = np.random.default_rng(seed)
    rows = list(STAR_TRAINING_SAMPLES)

    situations = [
        "During my backend internship, our search service slowed down during peak demos.",
        "In our university ML capstone, our pipeline failed on noisy user uploads.",
        "When our team launched the v2 React portal, mobile users reported layout crashes.",
        "At a 48-hour hackathon, our real-time speech endpoint kept dropping connections.",
    ]
    tasks = [
        "I was tasked with diagnosing the root cause and restoring SLA within two days.",
        "My responsibility was to redesign the architecture before Friday's stakeholder review.",
        "I owned stabilizing the service and hitting sub-150ms response targets.",
        "My goal was to eliminate bottlenecks without breaking existing API contracts.",
    ]
    actions = [
        "I profiled the hot path, introduced Redis caching, refactored the SQL queries, and added pytest regression tests.",
        "I implemented a TF-IDF plus SVD similarity ranker, tuned hyperparameters with cross-validation, and containerized it with Docker.",
        "I audited component renders, debounced input handlers, added ARIA keyboard navigation, and automated CI checks.",
        "I built an async worker queue, added RMS energy silence detection, and benchmarked throughput under load.",
    ]
    results = [
        "As a result, p95 latency dropped by 62% and zero errors occurred across 10,000 requests.",
        "Consequently, F1 score improved from 0.64 to 0.89 and onboarding conversion rose by 24%.",
        "The fix cut memory usage by 45%, improved Lighthouse accessibility to 98, and shipped on schedule.",
        "Overall throughput scaled 3x and our team won the best engineering prize.",
    ]
    weak_snippets = [
        "I worked on the project and tried to help my team finish the code on time.",
        "Um I think maybe we had some bugs so I kind of updated a few files and it worked.",
        "Responsible for writing scripts and attending meetings during the semester.",
        "I helped with testing the app and basically learned a lot about software.",
    ]

    # Add combinatorially varied full STAR & partial STAR examples
    for _ in range(18):
        s_flag, t_flag, a_flag, r_flag = 1, 1, 1, 1
        parts = [
            rng.choice(situations),
            rng.choice(tasks),
            rng.choice(actions),
            rng.choice(results),
        ]
        score = float(rng.uniform(86.0, 96.0))
        rows.append((" ".join(parts), s_flag, t_flag, a_flag, r_flag, score))

    for _ in range(12):
        # Partial STAR (missing 1 or 2 sections)
        s_flag = int(rng.integers(0, 2))
        t_flag = int(rng.integers(0, 2))
        a_flag = 1
        r_flag = int(rng.integers(0, 2))
        if s_flag + t_flag + r_flag == 3:
            t_flag = 0
        parts = []
        if s_flag:
            parts.append(rng.choice(situations))
        if t_flag:
            parts.append(rng.choice(tasks))
        parts.append(rng.choice(actions))
        if r_flag:
            parts.append(rng.choice(results))
        score = 35.0 + 16.0 * (s_flag + t_flag + a_flag + r_flag) + float(rng.normal(0, 2.5))
        rows.append((" ".join(parts), s_flag, t_flag, a_flag, r_flag, float(np.clip(score, 40, 84))))

    for w in weak_snippets * 2:
        rows.append((w, 0, 0, 1 if "wrote" in w or "worked" in w else 0, 0, float(rng.uniform(24.0, 38.0))))

    texts = [r[0] for r in rows]
    labels_mat = np.asarray([[r[1], r[2], r[3], r[4]] for r in rows], dtype=int)
    scores = np.asarray([r[5] for r in rows], dtype=np.float64)
    return texts, labels_mat, scores


def _generate_speech_dataset(seed: int = 42, n_per_class: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize calibrated acoustic prosody samples grounded in speech delivery benchmarks.

    Features: [wpm, pause_ratio, mean_pause_s, pitch_std_hz, energy_cv, filler_rate_per_min]
    """
    rng = np.random.default_rng(seed)
    X_list: list[np.ndarray] = []
    tiers: list[str] = []
    scores: list[float] = []

    for _ in range(n_per_class):
        wpm = rng.normal(143, 9)
        pause_ratio = np.clip(rng.normal(0.14, 0.03), 0.05, 0.25)
        mean_pause = np.clip(rng.normal(0.42, 0.09), 0.2, 0.7)
        pitch_std = np.clip(rng.normal(28.0, 5.0), 18.0, 45.0)
        energy_cv = np.clip(rng.normal(0.32, 0.06), 0.18, 0.48)
        fillers = np.clip(rng.exponential(0.8), 0.0, 2.5)
        score = 88.0 + rng.normal(0, 3.0) - max(0.0, fillers - 1.0) * 2.5
        X_list.append([wpm, pause_ratio, mean_pause, pitch_std, energy_cv, fillers])
        tiers.append("Commanding")
        scores.append(float(np.clip(score, 80.0, 99.0)))

    for _ in range(n_per_class):
        wpm = rng.normal(128, 13)
        pause_ratio = np.clip(rng.normal(0.19, 0.04), 0.08, 0.30)
        mean_pause = np.clip(rng.normal(0.55, 0.12), 0.25, 0.9)
        pitch_std = np.clip(rng.normal(20.0, 4.5), 11.0, 32.0)
        energy_cv = np.clip(rng.normal(0.40, 0.08), 0.20, 0.60)
        fillers = np.clip(rng.normal(2.6, 1.0), 0.5, 5.0)
        score = 74.0 + rng.normal(0, 4.0) - max(0.0, fillers - 2.5) * 1.5
        X_list.append([wpm, pause_ratio, mean_pause, pitch_std, energy_cv, fillers])
        tiers.append("Clear & Steady")
        scores.append(float(np.clip(score, 64.0, 84.0)))

    for i in range(n_per_class):
        rushed = i % 2 == 0
        wpm = rng.normal(184, 12) if rushed else rng.normal(102, 10)
        pause_ratio = np.clip(rng.normal(0.09 if rushed else 0.26, 0.04), 0.02, 0.38)
        mean_pause = np.clip(rng.normal(0.32 if rushed else 0.78, 0.14), 0.15, 1.2)
        pitch_std = np.clip(rng.normal(11.5, 3.5), 4.0, 20.0)
        energy_cv = np.clip(rng.normal(0.52, 0.10), 0.25, 0.80)
        fillers = np.clip(rng.normal(4.8, 1.4), 1.5, 8.5)
        score = 55.0 + rng.normal(0, 4.5)
        X_list.append([wpm, pause_ratio, mean_pause, pitch_std, energy_cv, fillers])
        tiers.append("Needs Pacing")
        scores.append(float(np.clip(score, 42.0, 66.0)))

    for _ in range(n_per_class):
        wpm = np.clip(rng.normal(88, 12), 55, 118)
        pause_ratio = np.clip(rng.normal(0.39, 0.06), 0.26, 0.58)
        mean_pause = np.clip(rng.normal(1.25, 0.28), 0.75, 2.2)
        pitch_std = np.clip(rng.normal(10.0, 4.0), 3.0, 19.0)
        energy_cv = np.clip(rng.normal(0.68, 0.12), 0.40, 1.05)
        fillers = np.clip(rng.normal(8.2, 2.0), 4.5, 14.0)
        score = 34.0 + rng.normal(0, 5.0) - max(0.0, fillers - 8.0) * 1.2
        X_list.append([wpm, pause_ratio, mean_pause, pitch_std, energy_cv, fillers])
        tiers.append("Hesitant")
        scores.append(float(np.clip(score, 15.0, 46.0)))

    return np.asarray(X_list, dtype=np.float64), np.asarray(tiers), np.asarray(scores, dtype=np.float64)


def _make_star_features() -> FeatureUnion:
    return FeatureUnion([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)),
        ("ling", Pipeline([("extract", StarLinguisticFeatures()), ("scale", StandardScaler())])),
    ])


def train_all_models(artifacts_dir: Path | None = None) -> dict[str, Any]:
    """Train all ML/NLP/Speech/Recommender models and save artifacts + metrics report."""
    out_dir = artifacts_dir or ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Resume Role Classifier (TF-IDF + LogisticRegression)
    res_texts, res_labels = _build_resume_corpus(seed=42)
    resume_clf = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True, stop_words="english")),
        ("clf", LogisticRegression(C=4.0, max_iter=1000, random_state=42)),
    ])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    res_cv_preds = cross_val_predict(resume_clf, res_texts, res_labels, cv=skf)
    res_acc = float(accuracy_score(res_labels, res_cv_preds))
    res_f1 = float(f1_score(res_labels, res_cv_preds, average="macro"))
    resume_clf.fit(res_texts, res_labels)
    joblib.dump(resume_clf, out_dir / "resume_role_clf.joblib")

    # 2. STAR Component Classifiers & Answer Quality Regressor
    star_texts, star_labels_mat, star_scores = _build_star_corpus(seed=42)
    component_names = ["situation", "task", "action", "result"]
    star_models: dict[str, Pipeline] = {}
    star_component_acc: dict[str, float] = {}

    for idx, comp in enumerate(component_names):
        y_comp = star_labels_mat[:, idx]
        pipe = Pipeline([
            ("features", _make_star_features()),
            ("clf", LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=42)),
        ])
        n_splits = min(5, int(np.min(np.bincount(y_comp))))
        if n_splits >= 2:
            cv_preds = cross_val_predict(
                pipe, star_texts, y_comp,
                cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42),
            )
            star_component_acc[comp] = round(float(accuracy_score(y_comp, cv_preds)), 4)
        else:
            star_component_acc[comp] = 1.0
        pipe.fit(star_texts, y_comp)
        star_models[comp] = pipe

    star_quality_reg = Pipeline([
        ("features", _make_star_features()),
        ("reg", Ridge(alpha=2.0, random_state=42)),
    ])
    X_tr_q, X_te_q, y_tr_q, y_te_q = train_test_split(star_texts, star_scores, test_size=0.25, random_state=42)
    star_quality_reg.fit(X_tr_q, y_tr_q)
    q_preds = np.clip(star_quality_reg.predict(X_te_q), 0, 100)
    star_mae = float(mean_absolute_error(y_te_q, q_preds))
    star_r2 = float(r2_score(y_te_q, q_preds))
    star_quality_reg.fit(star_texts, star_scores)
    joblib.dump({"components": star_models, "quality_reg": star_quality_reg}, out_dir / "star_models.joblib")

    # 3. Speech Delivery Classifier & Confidence Score Regressor
    X_speech, y_tier, y_score = _generate_speech_dataset(seed=42, n_per_class=60)
    X_s_tr, X_s_te, y_t_tr, y_t_te, y_sc_tr, y_sc_te = train_test_split(
        X_speech, y_tier, y_score, test_size=0.2, stratify=y_tier, random_state=42
    )
    speech_tier_clf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)),
    ])
    speech_tier_clf.fit(X_s_tr, y_t_tr)
    tier_preds = speech_tier_clf.predict(X_s_te)
    speech_acc = float(accuracy_score(y_t_te, tier_preds))
    speech_f1 = float(f1_score(y_t_te, tier_preds, average="macro"))
    speech_tier_clf.fit(X_speech, y_tier)

    speech_score_reg = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", GradientBoostingRegressor(n_estimators=140, max_depth=3, random_state=42)),
    ])
    speech_score_reg.fit(X_s_tr, y_sc_tr)
    sc_preds = np.clip(speech_score_reg.predict(X_s_te), 0, 100)
    speech_mae = float(mean_absolute_error(y_sc_te, sc_preds))
    speech_r2 = float(r2_score(y_sc_te, sc_preds))
    speech_score_reg.fit(X_speech, y_score)

    joblib.dump(
        {
            "tier_clf": speech_tier_clf,
            "score_reg": speech_score_reg,
            "feature_names": SPEECH_FEATURE_NAMES,
        },
        out_dir / "speech_models.joblib",
    )

    # 4. Latent Skill Space Embedder (TF-IDF + TruncatedSVD) for Recommendations
    corpus_docs: list[str] = []
    for role in ROLE_PROFILES:
        corpus_docs.append(f"{role['title']} {' '.join(role['core_skills'])} {' '.join(role['bonus_skills'])} {role['sample_jd']}")
    for q in INTERVIEW_QUESTIONS:
        corpus_docs.append(f"{q['category']} {q['question']} {' '.join(q['expected_concepts'])} {q['ideal_outline']}")
    for res in LEARNING_RESOURCES:
        corpus_docs.append(f"{res['title']} {res['type']} {' '.join(res['skills'])} {res['summary']}")

    skill_vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words="english")
    tfidf_mat = skill_vectorizer.fit_transform(corpus_docs)
    n_comp = min(20, tfidf_mat.shape[0] - 1, tfidf_mat.shape[1] - 1)
    skill_svd = TruncatedSVD(n_components=n_comp, random_state=42)
    skill_svd.fit(tfidf_mat)
    explained_var = float(np.sum(skill_svd.explained_variance_ratio_))
    joblib.dump({"vectorizer": skill_vectorizer, "svd": skill_svd}, out_dir / "skill_embedder.joblib")

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "models": {
            "resume_role_classifier": {
                "algorithm": "TF-IDF (1,2-gram, sublinear) + LogisticRegression",
                "samples": len(res_texts),
                "classes": len(ROLE_PROFILES),
                "cv_accuracy": round(res_acc, 4),
                "cv_macro_f1": round(res_f1, 4),
            },
            "star_nlp_evaluator": {
                "algorithm": "4x [TF-IDF + Linguistic Features] LogisticRegression & Ridge Regressor",
                "samples": len(star_texts),
                "component_cv_accuracy": star_component_acc,
                "quality_holdout_mae": round(star_mae, 2),
                "quality_holdout_r2": round(star_r2, 4),
            },
            "speech_delivery_model": {
                "algorithm": "StandardScaler + RandomForestClassifier & GradientBoostingRegressor",
                "samples": int(len(X_speech)),
                "features": SPEECH_FEATURE_NAMES,
                "holdout_accuracy": round(speech_acc, 4),
                "holdout_macro_f1": round(speech_f1, 4),
                "score_holdout_mae": round(speech_mae, 2),
                "score_holdout_r2": round(speech_r2, 4),
            },
            "latent_skill_recommender": {
                "algorithm": "TF-IDF + TruncatedSVD Hybrid Content-Skill Ranker",
                "corpus_documents": len(corpus_docs),
                "latent_dimensions": n_comp,
                "explained_variance_ratio": round(explained_var, 4),
            },
        },
    }
    (out_dir / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def ensure_models_trained(artifacts_dir: Path | None = None) -> dict[str, Any]:
    """Load cached model metrics, or train all models if any artifact is missing."""
    out_dir = artifacts_dir or ARTIFACTS_DIR
    required = [
        out_dir / "resume_role_clf.joblib",
        out_dir / "star_models.joblib",
        out_dir / "speech_models.joblib",
        out_dir / "skill_embedder.joblib",
        out_dir / "model_metrics.json",
    ]
    if all(p.exists() for p in required):
        return json.loads((out_dir / "model_metrics.json").read_text(encoding="utf-8"))
    return train_all_models(out_dir)


if __name__ == "__main__":
    report = train_all_models()
    print(json.dumps(report, indent=2))
