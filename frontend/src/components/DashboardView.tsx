import React from 'react';
import { Activity, Award, FileSearch, Mic, Sparkles, TrendingUp } from 'lucide-react';
import type { AnalyticsSummary } from '../types';
import { ScoreRing } from './ScoreRing';

interface DashboardViewProps {
  analytics: AnalyticsSummary | null;
  onNavigate: (tab: 'resume' | 'interview' | 'recommender') => void;
}

export const DashboardView: React.FC<DashboardViewProps> = ({ analytics, onNavigate }) => {
  const turnsChrono = [...(analytics?.recent_turns ?? [])].reverse().slice(-12);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="grid-4">
        <div className="kpi-card">
          <div className="kpi-label">Overall Interview Readiness</div>
          <div className="kpi-value" style={{ color: '#a5b4fc' }}>
            {analytics ? `${analytics.readiness_score}%` : '--'}
          </div>
          <div className="kpi-sub">Blends ATS (40%), NLP Answer (35%), Speech (25%)</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Latest Resume ATS Match</div>
          <div className="kpi-value" style={{ color: '#6ee7b7' }}>
            {analytics?.latest_ats_score !== null && analytics?.latest_ats_score !== undefined
              ? `${analytics.latest_ats_score}%`
              : 'Not run'}
          </div>
          <div className="kpi-sub">{analytics?.total_resumes_analyzed ?? 0} resume scans saved</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Avg Answer Content Score</div>
          <div className="kpi-value" style={{ color: '#67e8f9' }}>
            {analytics?.avg_interview_score !== null && analytics?.avg_interview_score !== undefined
              ? `${analytics.avg_interview_score}%`
              : 'Not run'}
          </div>
          <div className="kpi-sub">{analytics?.total_answers_practiced ?? 0} mock turns logged</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Avg Speech Delivery Score</div>
          <div className="kpi-value" style={{ color: '#fcd34d' }}>
            {analytics?.avg_speech_score !== null && analytics?.avg_speech_score !== undefined
              ? `${analytics.avg_speech_score}%`
              : 'Not run'}
          </div>
          <div className="kpi-sub">Pace, pitch variety, pauses & fillers</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="card-title">
            <TrendingUp size={18} color="#818cf8" /> Interview Performance Trajectory
          </h3>
          {turnsChrono.length >= 2 ? (
            <div style={{ paddingTop: 8 }}>
              <svg viewBox="0 0 460 170" style={{ width: '100%', height: 180 }}>
                {[25, 50, 75, 100].map((v) => {
                  const y = 145 - (v / 100) * 125;
                  return (
                    <g key={v}>
                      <line x1="34" y1={y} x2="446" y2={y} stroke="rgba(148,163,184,0.14)" strokeDasharray="4 4" />
                      <text x="6" y={y + 4} fill="#64748b" fontSize="10">{v}</text>
                    </g>
                  );
                })}
                {(() => {
                  const stepX = 400 / Math.max(turnsChrono.length - 1, 1);
                  const nlpPoints = turnsChrono
                    .map((t, i) => `${40 + i * stepX},${145 - (t.overall_score / 100) * 125}`)
                    .join(' ');
                  const spPoints = turnsChrono
                    .map((t, i) => `${40 + i * stepX},${145 - (t.speech_score / 100) * 125}`)
                    .join(' ');
                  return (
                    <>
                      <polyline fill="none" stroke="#6366f1" strokeWidth="2.8" points={nlpPoints} />
                      <polyline fill="none" stroke="#10b981" strokeWidth="2.4" strokeDasharray="5 3" points={spPoints} />
                      {turnsChrono.map((t, i) => (
                        <g key={t.id}>
                          <circle cx={40 + i * stepX} cy={145 - (t.overall_score / 100) * 125} r="4" fill="#818cf8" />
                          <circle cx={40 + i * stepX} cy={145 - (t.speech_score / 100) * 125} r="3.5" fill="#34d399" />
                        </g>
                      ))}
                    </>
                  );
                })()}
              </svg>
              <div style={{ display: 'flex', gap: 16, fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                <span><strong style={{ color: '#818cf8' }}>—</strong> NLP Content & STAR</span>
                <span><strong style={{ color: '#34d399' }}>--</strong> Speech Delivery</span>
              </div>
            </div>
          ) : (
            <div style={{ padding: '26px 8px', textAlign: 'center', color: 'var(--text-secondary)', fontSize: '0.88rem' }}>
              Complete at least 2 interview answers to visualize your content & speech progression curve.
            </div>
          )}
        </div>

        <div className="card" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
          <div>
            <h3 className="card-title">
              <Award size={18} color="#10b981" /> Readiness Snapshot & Quick Actions
            </h3>
            <div style={{ display: 'flex', justifyContent: 'space-around', flexWrap: 'wrap', gap: 12, padding: '8px 0 14px' }}>
              <ScoreRing score={analytics?.readiness_score ?? 0} label="Readiness" size={110} />
              <ScoreRing score={analytics?.latest_ats_score ?? 0} label="ATS Match" size={110} color="#10b981" />
              <ScoreRing score={analytics?.avg_speech_score ?? 0} label="Speech" size={110} color="#06b6d4" />
            </div>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10 }}>
            <button className="btn btn-primary" style={{ flex: 1 }} onClick={() => onNavigate('resume')}>
              <FileSearch size={16} /> Analyze Resume
            </button>
            <button className="btn btn-emerald" style={{ flex: 1 }} onClick={() => onNavigate('interview')}>
              <Mic size={16} /> Start Mock Interview
            </button>
            <button className="btn btn-secondary" style={{ flex: 1 }} onClick={() => onNavigate('recommender')}>
              <Sparkles size={16} /> View Prep Plan
            </button>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="card-title">
            <Activity size={18} color="#06b6d4" /> Extracted Resume Skills & Gaps
          </h3>
          {analytics && analytics.latest_skills.length > 0 ? (
            <>
              <div className="label">Detected Skills ({analytics.latest_skills.length})</div>
              <div className="chip-wrap" style={{ marginBottom: 14 }}>
                {analytics.latest_skills.slice(0, 14).map((s) => (
                  <span key={s} className="chip chip-green">{s}</span>
                ))}
              </div>
              <div className="label">Priority Skill Gaps ({analytics.latest_missing_skills.length})</div>
              <div className="chip-wrap">
                {analytics.latest_missing_skills.slice(0, 10).map((s) => (
                  <span key={s} className="chip chip-rose">{s}</span>
                ))}
              </div>
            </>
          ) : (
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.88rem' }}>
              No resume analyzed yet. Upload a PDF/DOCX or run the built-in sample resume to map your skill graph.
            </p>
          )}
        </div>

        <div className="card">
          <h3 className="card-title">Recent Mock Interview Turns</h3>
          {analytics && analytics.recent_turns.length > 0 ? (
            <div className="scroll-list">
              {analytics.recent_turns.slice(0, 5).map((t) => (
                <div
                  key={t.id}
                  style={{
                    padding: 12,
                    borderRadius: 10,
                    background: 'var(--bg-elevated)',
                    border: '1px solid var(--border)',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, marginBottom: 4 }}>
                    <span className="chip chip-indigo">{t.category}</span>
                    <span style={{ fontSize: '0.8rem', fontWeight: 700, color: '#6ee7b7' }}>
                      NLP {t.overall_score}% • Speech {t.speech_score}% ({t.delivery_tier})
                    </span>
                  </div>
                  <div style={{ fontSize: '0.85rem', color: 'var(--text-primary)' }}>{t.question_text}</div>
                </div>
              ))}
            </div>
          ) : (
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.88rem' }}>
              No interview turns recorded yet. Head to the AI Interview Coach tab to practice with voice or text.
            </p>
          )}
        </div>
      </div>
    </div>
  );
};
