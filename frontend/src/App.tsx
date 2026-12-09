import React, { useCallback, useEffect, useState } from 'react';
import {
  BrainCircuit,
  FileSearch,
  KeyRound,
  LayoutDashboard,
  Mic,
  Sparkles,
} from 'lucide-react';
import {
  fetchAnalytics,
  fetchModelMetrics,
  fetchQuestions,
  fetchRecommendations,
  fetchRoles,
} from './api';
import { DashboardView } from './components/DashboardView';
import { InterviewCoachView } from './components/InterviewCoachView';
import { RecommendationsView } from './components/RecommendationsView';
import { ResumeAnalyzerView } from './components/ResumeAnalyzerView';
import type {
  AnalyticsSummary,
  InterviewQuestion,
  ModelMetricsReport,
  RecommendationsResponse,
  ResumeAnalysisResult,
  RoleProfile,
} from './types';

type TabId = 'dashboard' | 'resume' | 'interview' | 'recommender';

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('dashboard');
  const [roles, setRoles] = useState<RoleProfile[]>([]);
  const [targetRoleId, setTargetRoleId] = useState('ml_ai_engineer');
  const [questions, setQuestions] = useState<InterviewQuestion[]>([]);
  const [selectedQuestion, setSelectedQuestion] = useState<InterviewQuestion | null>(null);
  const [analytics, setAnalytics] = useState<AnalyticsSummary | null>(null);
  const [recommendations, setRecommendations] = useState<RecommendationsResponse | null>(null);
  const [modelMetrics, setModelMetrics] = useState<ModelMetricsReport | null>(null);
  const [latestResumeResult, setLatestResumeResult] = useState<ResumeAnalysisResult | null>(null);
  const [latestResumeText, setLatestResumeText] = useState('');
  const [showKeyModal, setShowKeyModal] = useState(false);
  const [apiKey, setApiKey] = useState(() => localStorage.getItem('preppulse_genai_key') || '');

  const refreshDynamicState = useCallback(async (roleId: string) => {
    const [ana, recs, qs] = await Promise.all([
      fetchAnalytics(),
      fetchRecommendations(roleId),
      fetchQuestions(roleId),
    ]);
    setAnalytics(ana);
    setRecommendations(recs);
    setQuestions(qs);
    setSelectedQuestion((prev) => prev || qs[0] || null);
  }, []);

  useEffect(() => {
    Promise.all([fetchRoles(), fetchModelMetrics()])
      .then(([roleList, metrics]) => {
        setRoles(roleList);
        setModelMetrics(metrics);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    refreshDynamicState(targetRoleId).catch(() => {});
  }, [targetRoleId, refreshDynamicState]);

  const handleResumeEvaluated = (res: ResumeAnalysisResult, rawText: string) => {
    setLatestResumeResult(res);
    setLatestResumeText(rawText);
    refreshDynamicState(targetRoleId).catch(() => {});
  };

  const handleSaveKey = () => {
    localStorage.setItem('preppulse_genai_key', apiKey.trim());
    setShowKeyModal(false);
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <BrainCircuit size={22} />
          </div>
          <div>
            <div className="brand-title">PrepPulse AI — Interview Coach &amp; Resume Analyzer</div>
            <div className="brand-sub">
              NLP • Acoustic Speech DSP • Hybrid Recommender • GenAI Coaching
            </div>
          </div>
        </div>

        <div className="topbar-controls">
          <div>
            <select
              aria-label="Target Role"
              className="select"
              style={{ minWidth: 215 }}
              value={targetRoleId}
              onChange={(e) => {
                setTargetRoleId(e.target.value);
                setSelectedQuestion(null);
              }}
            >
              {roles.map((r) => (
                <option key={r.id} value={r.id}>
                  Target: {r.title}
                </option>
              ))}
            </select>
          </div>
          <button className="btn btn-secondary" onClick={() => setShowKeyModal(true)}>
            <KeyRound size={15} />
            {apiKey.trim() ? 'GenAI Key Connected' : 'GenAI Key (Optional)'}
          </button>
        </div>
      </header>

      <nav className="nav-tabs">
        <button
          className={`nav-tab ${activeTab === 'dashboard' ? 'active' : ''}`}
          onClick={() => setActiveTab('dashboard')}
        >
          <LayoutDashboard size={16} /> Overview &amp; Analytics
        </button>
        <button
          className={`nav-tab ${activeTab === 'resume' ? 'active' : ''}`}
          onClick={() => setActiveTab('resume')}
        >
          <FileSearch size={16} /> Resume Analyzer (NLP/ATS)
        </button>
        <button
          className={`nav-tab ${activeTab === 'interview' ? 'active' : ''}`}
          onClick={() => setActiveTab('interview')}
        >
          <Mic size={16} /> AI Interview Coach (Speech + STAR)
        </button>
        <button
          className={`nav-tab ${activeTab === 'recommender' ? 'active' : ''}`}
          onClick={() => setActiveTab('recommender')}
        >
          <Sparkles size={16} /> Recommender &amp; ML Models
        </button>
      </nav>

      {activeTab === 'dashboard' && (
        <DashboardView analytics={analytics} onNavigate={setActiveTab} />
      )}

      {activeTab === 'resume' && (
        <ResumeAnalyzerView
          roles={roles}
          targetRoleId={targetRoleId}
          latestResult={latestResumeResult}
          onResult={handleResumeEvaluated}
        />
      )}

      {activeTab === 'interview' && (
        <InterviewCoachView
          questions={questions}
          targetRoleId={targetRoleId}
          resumeText={latestResumeText}
          missingSkills={latestResumeResult?.missing_skills || analytics?.latest_missing_skills || []}
          apiKey={apiKey.trim()}
          selectedQuestion={selectedQuestion}
          onSelectQuestion={setSelectedQuestion}
          onEvaluated={() => refreshDynamicState(targetRoleId).catch(() => {})}
        />
      )}

      {activeTab === 'recommender' && (
        <RecommendationsView
          recommendations={recommendations}
          modelMetrics={modelMetrics}
          onMetricsUpdated={setModelMetrics}
          onPracticeQuestion={(q) => {
            setSelectedQuestion(q);
            setActiveTab('interview');
          }}
        />
      )}

      {showKeyModal && (
        <div className="modal-backdrop" onClick={() => setShowKeyModal(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <h3 className="card-title">
              <KeyRound size={18} color="#818cf8" /> Optional GenAI API Key
            </h3>
            <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              The platform runs 100% locally using our trained ML/NLP/DSP models without any API key.
              Add a Google Gemini (<span className="mono">AIza...</span>) or OpenAI (<span className="mono">sk-...</span>)
              key if you also want live LLM rewrites and custom question synthesis.
            </p>
            <input
              type="password"
              className="input"
              placeholder="Paste Gemini or OpenAI API key (stored in browser only)..."
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
            />
            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10, marginTop: 14 }}>
              <button className="btn btn-secondary" onClick={() => setShowKeyModal(false)}>
                Cancel
              </button>
              <button className="btn btn-primary" onClick={handleSaveKey}>
                Save Key
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
