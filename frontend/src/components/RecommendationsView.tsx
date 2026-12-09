import React, { useState } from 'react';
import { BookOpen, Compass, Cpu, Play, RefreshCw } from 'lucide-react';
import { retrainModelsApi } from '../api';
import type { InterviewQuestion, ModelMetricsReport, RecommendationsResponse } from '../types';

interface RecommendationsViewProps {
  recommendations: RecommendationsResponse | null;
  modelMetrics: ModelMetricsReport | null;
  onPracticeQuestion: (q: InterviewQuestion) => void;
  onMetricsUpdated: (m: ModelMetricsReport) => void;
}

export const RecommendationsView: React.FC<RecommendationsViewProps> = ({
  recommendations,
  modelMetrics,
  onPracticeQuestion,
  onMetricsUpdated,
}) => {
  const [retraining, setRetraining] = useState(false);

  const handleRetrain = async () => {
    setRetraining(true);
    try {
      const fresh = await retrainModelsApi();
      onMetricsUpdated(fresh);
    } finally {
      setRetraining(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {recommendations && (
        <>
          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
              <h3 className="card-title" style={{ margin: 0 }}>
                <Compass size={18} color="#10b981" /> Best-Fit Career Roles (Skill Graph Match)
              </h3>
              <span className="chip chip-indigo">
                Adaptive Difficulty: {recommendations.profile_signals.adaptive_difficulty}
              </span>
            </div>
            <div className="grid-3">
              {recommendations.recommended_roles.slice(0, 3).map((role, idx) => (
                <div
                  key={role.role_id}
                  style={{
                    padding: 14,
                    borderRadius: 12,
                    background: 'var(--bg-elevated)',
                    border: `1px solid ${idx === 0 ? 'rgba(16,185,129,0.45)' : 'var(--border)'}`,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                    <span style={{ fontWeight: 700, fontSize: '0.92rem' }}>{role.title}</span>
                    <span className="chip chip-green">{role.fit_score}% fit</span>
                  </div>
                  <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginBottom: 8 }}>{role.level}</div>
                  <div className="label">Missing Core Skills</div>
                  <div className="chip-wrap">
                    {role.missing_core_skills.length > 0 ? (
                      role.missing_core_skills.slice(0, 4).map((s) => (
                        <span key={s} className="chip chip-rose">{s}</span>
                      ))
                    ) : (
                      <span className="chip chip-green">All core skills matched</span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h3 className="card-title">
                <Play size={18} color="#818cf8" /> Recommended Next Practice Questions
              </h3>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {recommendations.recommended_questions.map((q) => (
                  <div
                    key={q.id}
                    style={{
                      padding: 12,
                      borderRadius: 12,
                      background: 'var(--bg-elevated)',
                      border: '1px solid var(--border)',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, marginBottom: 6 }}>
                      <div style={{ display: 'flex', gap: 6 }}>
                        <span className="chip chip-indigo">{q.category}</span>
                        <span className="chip">{q.difficulty}</span>
                      </div>
                      <span className="mono" style={{ fontSize: '0.78rem', color: '#6ee7b7' }}>
                        {q.recommendation_score}% match
                      </span>
                    </div>
                    <div style={{ fontSize: '0.86rem', lineHeight: 1.45, marginBottom: 6 }}>{q.question}</div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                      <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>{q.reason}</span>
                      <button
                        className="btn btn-primary"
                        style={{ padding: '6px 12px', fontSize: '0.76rem' }}
                        onClick={() => onPracticeQuestion(q)}
                      >
                        Practice Now
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="card">
              <h3 className="card-title">
                <BookOpen size={18} color="#06b6d4" /> Personalized Study &amp; Speech Drills
              </h3>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {recommendations.recommended_resources.map((res) => (
                  <div
                    key={res.id}
                    style={{
                      padding: 12,
                      borderRadius: 12,
                      background: 'var(--bg-elevated)',
                      border: '1px solid var(--border)',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                      <span style={{ fontWeight: 700, fontSize: '0.88rem' }}>{res.title}</span>
                      <span className="chip chip-indigo">{res.duration_min} min</span>
                    </div>
                    <div style={{ fontSize: '0.75rem', color: '#67e8f9', marginBottom: 6 }}>
                      {res.type} • Why: {res.reason}
                    </div>
                    <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginBottom: 6 }}>
                      {res.summary}
                    </div>
                    {res.action_steps.map((st, idx) => (
                      <div key={idx} style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                        → {st}
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            </div>
          </div>
        </>
      )}

      {/* ML Model Cards & Evaluation Metrics */}
      {modelMetrics && (
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 14 }}>
            <h3 className="card-title" style={{ margin: 0 }}>
              <Cpu size={18} color="#f59e0b" /> Trained AI/ML Model Cards &amp; Evaluation Benchmarks
            </h3>
            <button className="btn btn-secondary" onClick={handleRetrain} disabled={retraining}>
              <RefreshCw size={14} /> {retraining ? 'Retraining...' : 'Retrain Models'}
            </button>
          </div>
          <div className="grid-2">
            {Object.entries(modelMetrics.models).map(([name, info]) => (
              <div
                key={name}
                style={{
                  padding: 14,
                  borderRadius: 12,
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border)',
                }}
              >
                <div style={{ fontWeight: 700, fontSize: '0.9rem', marginBottom: 4, textTransform: 'capitalize' }}>
                  {name.replace(/_/g, ' ')}
                </div>
                <div style={{ fontSize: '0.78rem', color: '#a5b4fc', marginBottom: 8 }}>
                  {String(info.algorithm ?? '')}
                </div>
                <pre
                  className="mono"
                  style={{
                    margin: 0,
                    fontSize: '0.75rem',
                    color: 'var(--text-secondary)',
                    whiteSpace: 'pre-wrap',
                  }}
                >
                  {JSON.stringify(
                    Object.fromEntries(Object.entries(info).filter(([k]) => k !== 'algorithm')),
                    null,
                    2,
                  )}
                </pre>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
