"""Reusable scikit-learn feature transformers for STAR behavioral NLP analysis."""

from __future__ import annotations

import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from backend.data.knowledge_base import ACTION_VERBS, HEDGING_PHRASES

_SITUATION_CUES = (
    "during", "when", "while", "at my", "last semester", "in our", "previous role",
    "internship", "hackathon", "capstone", "project", "production", "incident", "spiked",
)
_TASK_CUES = (
    "tasked", "responsible", "responsibility", "goal", "needed to", "assigned",
    "objective", "my job", "owned", "deadline", "target", "challenge was", "had to",
)
_RESULT_CUES = (
    "as a result", "consequently", "resulted in", "outcome", "impact", "improved",
    "reduced", "increased", "dropped", "cut", "scaled", "achieved", "saved", "doubled",
    "zero", "won", "ahead of schedule", "uptime",
)
_METRIC_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|ms|s|x|gb|mb|kb|rps|users|requests|days|weeks|hours)?\b", re.I)


class StarLinguisticFeatures(BaseEstimator, TransformerMixin):
    """Extract structural, STAR-cue, action-verb, metric, and hedging features from text."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            low = (text or "").lower()
            words = re.findall(r"\b[a-z']+\b", low)
            word_count = max(len(words), 1)

            sit_hits = sum(1 for c in _SITUATION_CUES if c in low)
            task_hits = sum(1 for c in _TASK_CUES if c in low)
            act_hits = sum(1 for v in ACTION_VERBS if re.search(rf"\b{re.escape(v)}\b", low))
            res_hits = sum(1 for c in _RESULT_CUES if c in low)
            metric_hits = len(re.findall(r"\d+(?:\.\d+)?%|\b\d+(?:\.\d+)?\s*(?:ms|x|gb|mb|rps|s)\b|\b\d{2,}\b", low))
            hedge_hits = sum(1 for h in HEDGING_PHRASES if h in low)
            first_person_ownership = len(re.findall(r"\b(?:i|my)\b", low))

            rows.append([
                min(word_count / 100.0, 2.5),
                sit_hits,
                task_hits,
                act_hits,
                res_hits,
                metric_hits,
                hedge_hits,
                min(first_person_ownership / 8.0, 2.0),
            ])
        return np.asarray(rows, dtype=np.float64)
