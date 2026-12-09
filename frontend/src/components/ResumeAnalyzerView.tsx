import React, { useRef, useState } from 'react';
import { CheckCircle2, FileText, Sparkles, Upload, Wrench } from 'lucide-react';
import { analyzeResumeApi } from '../api';
import type { ResumeAnalysisResult, RoleProfile } from '../types';
import { ScoreRing } from './ScoreRing';

const SAMPLE_RESUME = `Aarav Sharma
aarav.sharma@university.edu | github.com/aarav-ml | linkedin.com/in/aaravsharma

EDUCATION
B.Tech in Computer Science & Engineering (AI/ML Track) — GPA: 8.9/10

EXPERIENCE
Machine Learning & Backend Intern | FinTech Labs (May 2025 – Aug 2025)
- Engineered an NLP document classifier using Python, scikit-learn, and TF-IDF + SVD embeddings, improving macro F1 score by 19% across 12,000 support tickets.
- Built FastAPI inference endpoints backed by Redis caching and PostgreSQL, reducing p95 latency from 480ms to 145ms.
- Responsible for deploying Docker containers and writing unit tests in pytest.

PROJECTS
AI Career & Semantic Search Platform | Python, React, TypeScript, FAISS, Docker
- Architected a hybrid recommendation system combining cosine similarity and collaborative filtering for 400+ student profiles.
- Worked on the React and Tailwind CSS frontend dashboard to display skill gap charts and real-time analytics.

SKILLS
Languages: Python, TypeScript, JavaScript, SQL, C++
ML & NLP: scikit-learn, PyTorch, NLP, TF-IDF, Embeddings, RAG, Recommendation System, Pandas, NumPy
Web & Cloud: FastAPI, React, REST API, PostgreSQL, Redis, Docker, Git, Pytest`;

interface ResumeAnalyzerViewProps {
  roles: RoleProfile[];
  targetRoleId: string;
  onResult: (result: ResumeAnalysisResult, rawText: string) => void;
  latestResult: ResumeAnalysisResult | null;
}

export const ResumeAnalyzerView: React.FC<ResumeAnalyzerViewProps> = ({
  roles,
  targetRoleId,
  onResult,
  latestResult,
}) => {
  const [resumeText, setResumeText] = useState(SAMPLE_RESUME);
  const [customJd, setCustomJd] = useState('');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const activeRole = roles.find((r) => r.id === targetRoleId);

  const handleAnalyze = async () => {
    setError(null);
    setLoading(true);
    try {
      const res = await analyzeResumeApi({
        targetRoleId,
        jobDescription: customJd,
        resumeText,
        file: selectedFile,
      });
      onResult(res, res.extracted_text_preview || resumeText);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Resume analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {error && <div className="alert-error">{error}</div>}

      <div className="grid-2">
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
            <h3 className="card-title" style={{ margin: 0 }}>
              <FileText size={18} color="#818cf8" /> Resume Input (PDF / DOCX / Text)
            </h3>
            <button
              className="btn btn-secondary"
              style={{ padding: '6px 12px', fontSize: '0.78rem' }}
              onClick={() => {
                setSelectedFile(null);
                setResumeText(SAMPLE_RESUME);
              }}
            >
              Load Sample Resume
            </button>
          </div>

          <div
            className="upload-zone"
            onClick={() => fileInputRef.current?.click()}
            style={{ marginBottom: 14 }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.docx,.doc,.txt,.md"
              style={{ display: 'none' }}
              onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
            />
            <Upload size={22} color="#818cf8" style={{ marginBottom: 6 }} />
            <div style={{ fontSize: '0.88rem', fontWeight: 600 }}>
              {selectedFile ? `Selected: ${selectedFile.name}` : 'Click to upload PDF, DOCX, or TXT resume'}
            </div>
            <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: 2 }}>
              Or edit/paste resume text directly below
            </div>
          </div>

          <label className="label">Resume Text</label>
          <textarea
            className="textarea"
            rows={10}
            value={resumeText}
            onChange={(e) => setResumeText(e.target.value)}
            placeholder="Paste your resume text here..."
          />

          <div style={{ marginTop: 14 }}>
            <label className="label">
              Target Job Description (optional — defaults to {activeRole?.title || 'selected role'} benchmark JD)
            </label>
            <textarea
              className="textarea"
              rows={3}
              value={customJd}
              onChange={(e) => setCustomJd(e.target.value)}
              placeholder={activeRole?.sample_jd || 'Paste a specific Job Description to match against...'}
            />
          </div>

          <button
            className="btn btn-primary"
            style={{ width: '100%', marginTop: 14 }}
            onClick={handleAnalyze}
            disabled={loading}
          >
            <Sparkles size={16} />
            {loading ? 'Running NLP & ATS Pipeline...' : 'Analyze Resume & Predict Role Fit'}
          </button>
        </div>

        <div className="card">
          <h3 className="card-title">ATS Readiness & ML Role Classification</h3>
          {latestResult ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 22, flexWrap: 'wrap' }}>
                <ScoreRing score={latestResult.ats_score} label="ATS Readiness" size={126} />
                <div style={{ flex: 1, minWidth: 220, display: 'flex', flexDirection: 'column', gap: 9 }}>
                  {[
                    { label: 'Core & JD Skill Match', val: latestResult.score_breakdown.skill_match_pct },
                    { label: 'Latent SVD Semantic Fit', val: latestResult.score_breakdown.semantic_similarity_pct },
                    { label: 'Lexical ATS Keyword Fit', val: latestResult.score_breakdown.lexical_ats_pct },
                    { label: 'Bullet Impact & Metrics', val: latestResult.score_breakdown.bullet_impact_pct },
                    { label: 'Resume Section Structure', val: latestResult.score_breakdown.structure_pct },
                  ].map((item) => (
                    <div key={item.label}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: 4 }}>
                        <span style={{ color: 'var(--text-secondary)' }}>{item.label}</span>
                        <span className="mono" style={{ fontWeight: 600 }}>{item.val}%</span>
                      </div>
                      <div className="progress-track">
                        <div className="progress-fill" style={{ width: `${Math.min(100, item.val)}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <hr className="divider" />

              <div>
                <div className="label">ML Role Classifier Probabilities (TF-IDF + LogisticRegression)</div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
                  {latestResult.predicted_roles.slice(0, 4).map((rp) => (
                    <div key={rp.role_id} style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      <span style={{ width: 175, fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                        {rp.role_title}
                      </span>
                      <div className="progress-track" style={{ flex: 1 }}>
                        <div
                          className="progress-fill"
                          style={{
                            width: `${rp.probability}%`,
                            background: 'linear-gradient(90deg, #10b981, #06b6d4)',
                          }}
                        />
                      </div>
                      <span className="mono" style={{ width: 48, textAlign: 'right', fontSize: '0.78rem' }}>
                        {rp.probability}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <hr className="divider" />

              <div>
                <div className="label">Matched Skills ({latestResult.matched_skills.length})</div>
                <div className="chip-wrap" style={{ marginBottom: 12 }}>
                  {latestResult.matched_skills.map((s) => (
                    <span key={s} className="chip chip-green">{s}</span>
                  ))}
                </div>
                <div className="label">Missing Target Skills ({latestResult.missing_skills.length})</div>
                <div className="chip-wrap">
                  {latestResult.missing_skills.map((s) => (
                    <span key={s} className="chip chip-rose">{s}</span>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div style={{ padding: '48px 16px', textAlign: 'center', color: 'var(--text-secondary)' }}>
              Click <strong>Analyze Resume &amp; Predict Role Fit</strong> to run skill extraction,
              TF-IDF/SVD semantic matching, bullet impact auditing, and ML role classification.
            </div>
          )}
        </div>
      </div>

      {latestResult && (
        <div className="grid-2">
          <div className="card">
            <h3 className="card-title">
              <Wrench size={18} color="#f59e0b" /> Bullet Impact &amp; XYZ Rewrite Coach
            </h3>
            {latestResult.audit.improvement_bullets.length > 0 ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                {latestResult.audit.improvement_bullets.map((b, idx) => (
                  <div
                    key={idx}
                    style={{
                      padding: 12,
                      borderRadius: 12,
                      background: 'var(--bg-elevated)',
                      border: '1px solid var(--border)',
                    }}
                  >
                    <div style={{ fontSize: '0.82rem', color: '#fda4af', marginBottom: 4 }}>
                      Original: {b.original}
                    </div>
                    <div style={{ fontSize: '0.76rem', color: '#fcd34d', marginBottom: 6 }}>
                      Issue: {b.issue}
                    </div>
                    <div style={{ fontSize: '0.82rem', color: '#6ee7b7' }}>
                      XYZ Suggestion: {b.suggested_rewrite}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p style={{ color: '#6ee7b7', fontSize: '0.88rem' }}>
                All detected bullets demonstrate strong action verbs and quantified impact!
              </p>
            )}
          </div>

          <div className="card">
            <h3 className="card-title">
              <CheckCircle2 size={18} color="#10b981" /> Actionable ATS Recommendations
            </h3>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              {latestResult.recommendations.map((rec, i) => (
                <div
                  key={i}
                  style={{
                    padding: 12,
                    borderRadius: 10,
                    background: 'var(--bg-elevated)',
                    border: '1px solid var(--border)',
                    fontSize: '0.86rem',
                    lineHeight: 1.45,
                  }}
                >
                  {rec}
                </div>
              ))}
              {latestResult.audit.strong_bullets.length > 0 && (
                <>
                  <div className="label" style={{ marginTop: 6 }}>Top High-Impact Bullets Detected</div>
                  {latestResult.audit.strong_bullets.map((sb, i) => (
                    <div key={i} style={{ fontSize: '0.82rem', color: '#6ee7b7' }}>
                      ✓ {sb}
                    </div>
                  ))}
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
