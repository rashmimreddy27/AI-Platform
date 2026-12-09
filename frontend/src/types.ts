export interface RoleProfile {
  id: string;
  title: string;
  level: string;
  core_skills: string[];
  bonus_skills: string[];
  sample_jd: string;
}

export interface ResumeAnalysisResult {
  analysis_id?: number;
  target_role: { id: string; title: string };
  ats_score: number;
  score_breakdown: {
    skill_match_pct: number;
    semantic_similarity_pct: number;
    lexical_ats_pct: number;
    bullet_impact_pct: number;
    structure_pct: number;
  };
  predicted_roles: Array<{ role_id: string; role_title: string; probability: number }>;
  extracted_skills: {
    skills: string[];
    by_category: Record<string, string[]>;
    count: number;
  };
  matched_skills: string[];
  missing_skills: string[];
  missing_core_skills: string[];
  bonus_skills_present: string[];
  audit: {
    word_count: number;
    sections_present: Record<string, boolean>;
    links_present: Record<string, boolean>;
    bullet_count: number;
    action_verb_count: number;
    quantified_bullet_count: number;
    action_verb_ratio: number;
    quantified_ratio: number;
    section_score: number;
    impact_score: number;
    strong_bullets: string[];
    improvement_bullets: Array<{
      original: string;
      issue: string;
      suggested_rewrite: string;
    }>;
  };
  recommendations: string[];
  extracted_text_preview?: string;
}

export interface InterviewQuestion {
  id: string;
  role: string;
  category: string;
  difficulty: string;
  question: string;
  expected_concepts: string[];
  ideal_outline?: string;
  recommendation_score?: number;
  reason?: string;
}

export interface InterviewEvaluationResponse {
  turn_id: number;
  nlp_evaluation: {
    category: string;
    overall_score: number;
    subscores: {
      star_structure: number;
      technical_relevance: number;
      clarity_confidence: number;
      concept_coverage_pct: number;
    };
    star_breakdown: Record<string, { present: boolean; confidence_pct: number }>;
    star_completeness_count: number;
    covered_concepts: string[];
    missed_concepts: string[];
    word_count: number;
    action_verbs_used: string[];
    hedging_phrases: string[];
    has_quantified_metrics: boolean;
    strengths: string[];
    improvements: string[];
    ideal_outline: string;
  };
  speech_analysis: {
    audio_analyzed: boolean;
    duration_seconds: number;
    sample_rate: number | null;
    delivery_tier: string;
    tier_probabilities: Record<string, number>;
    confidence_score: number;
    metrics: {
      wpm: number;
      pause_ratio_pct: number | null;
      mean_pause_s: number | null;
      long_pauses: number | null;
      mean_pitch_hz: number | null;
      pitch_std_hz: number | null;
      pitch_range_semitones: number | null;
      energy_cv: number | null;
      filler_count: number;
      filler_rate_per_min: number;
    };
    filler_breakdown: Record<string, number>;
    hedging_phrases: string[];
    energy_envelope: number[];
    coaching_tips: string[];
  };
  coaching: {
    provider: string;
    executive_feedback: string;
    rewritten_answer: string;
    follow_up_question: string;
  };
}

export interface RecommendationsResponse {
  target_role_id: string;
  recommended_questions: InterviewQuestion[];
  recommended_resources: Array<{
    id: string;
    title: string;
    type: string;
    duration_min: number;
    skills: string[];
    summary: string;
    action_steps: string[];
    recommendation_score: number;
    reason: string;
  }>;
  recommended_roles: Array<{
    role_id: string;
    title: string;
    level: string;
    fit_score: number;
    matched_core_skills: string[];
    missing_core_skills: string[];
  }>;
  profile_signals: {
    known_skills_count: number;
    skill_gaps_count: number;
    weak_star_dimensions: string[];
    speech_coaching_needed: boolean;
    adaptive_difficulty: string;
  };
}

export interface AnalyticsSummary {
  readiness_score: number;
  latest_ats_score: number | null;
  avg_interview_score: number | null;
  avg_speech_score: number | null;
  total_resumes_analyzed: number;
  total_answers_practiced: number;
  latest_skills: string[];
  latest_missing_skills: string[];
  recent_resumes: Array<{
    id: number;
    created_at: string;
    filename: string;
    target_role_id: string;
    ats_score: number;
    skills: string[];
    missing_skills: string[];
  }>;
  recent_turns: Array<{
    id: number;
    created_at: string;
    target_role_id: string;
    question_id: string | null;
    question_text: string;
    category: string;
    overall_score: number;
    speech_score: number;
    delivery_tier: string;
    star_breakdown: Record<string, { present: boolean; confidence_pct: number }>;
    speech_metrics: Record<string, number | null>;
  }>;
}

export interface ModelMetricsReport {
  trained_at: string;
  models: Record<string, Record<string, unknown>>;
}
