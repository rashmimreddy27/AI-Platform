import React, { useEffect, useRef, useState } from 'react';
import {
  AudioWaveform,
  Bot,
  Check,
  Mic,
  RefreshCw,
  Send,
  Sparkles,
  Square,
  Upload,
  Wand2,
} from 'lucide-react';
import { evaluateInterviewApi, generateTailoredQuestionsApi } from '../api';
import type { InterviewEvaluationResponse, InterviewQuestion } from '../types';
import { startWavRecording, type WavRecorderSession } from '../utils/wavRecorder';
import { ScoreRing } from './ScoreRing';

const SAMPLE_ANSWERS: Record<string, string> = {
  behavioral:
    'During my summer ML internship, our document triage API began timing out under peak demo load. I was tasked with diagnosing the bottleneck and bringing p95 latency under 200ms within three days. I profiled the endpoint, replaced unindexed SQL lookups with Redis caching, and vectorized TF-IDF inference in batches. As a result, p95 latency dropped by 68% from 620ms to 195ms with zero failed requests.',
  technical:
    'To handle cold-start in a hybrid recommendation system, I start with content-based filtering using TF-IDF and TruncatedSVD embeddings of candidate skills and job descriptions paired with cosine similarity. As interaction history grows, I blend collaborative filtering signals and implicit feedback like completion rate, while tracking precision, recall, and diversity to avoid repetitive recommendations.',
  system_design:
    'I would place a Redis token-bucket rate limiter at the API gateway returning HTTP 429 with Retry-After headers during traffic spikes. Heavy audio DSP and ML inference tasks are decoupled onto an async worker queue with idempotency keys, backpressure monitoring, and readiness probes so the FastAPI tier remains responsive.',
};

interface InterviewCoachViewProps {
  questions: InterviewQuestion[];
  targetRoleId: string;
  resumeText: string;
  missingSkills: string[];
  apiKey: string;
  selectedQuestion: InterviewQuestion | null;
  onSelectQuestion: (q: InterviewQuestion) => void;
  onEvaluated: () => void;
}

export const InterviewCoachView: React.FC<InterviewCoachViewProps> = ({
  questions,
  targetRoleId,
  resumeText,
  missingSkills,
  apiKey,
  selectedQuestion,
  onSelectQuestion,
  onEvaluated,
}) => {
  const [categoryFilter, setCategoryFilter] = useState<string>('all');
  const [customQuestions, setCustomQuestions] = useState<InterviewQuestion[]>([]);
  const [answerText, setAnswerText] = useState('');
  const [recording, setRecording] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null);
  const [audioName, setAudioName] = useState<string>('');
  const [audioDuration, setAudioDuration] = useState<number | undefined>(undefined);
  const [loading, setLoading] = useState(false);
  const [genLoading, setGenLoading] = useState(false);
  const [genProvider, setGenProvider] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [evaluation, setEvaluation] = useState<InterviewEvaluationResponse | null>(null);

  const recorderRef = useRef<WavRecorderSession | null>(null);
  const speechRecRef = useRef<{ stop: () => void } | null>(null);
  const timerRef = useRef<number | null>(null);
  const wavInputRef = useRef<HTMLInputElement>(null);

  const allQuestions = [...customQuestions, ...questions];
  const filteredQuestions =
    categoryFilter === 'all'
      ? allQuestions
      : allQuestions.filter((q) => q.category === categoryFilter);

  const activeQuestion = selectedQuestion || filteredQuestions[0] || allQuestions[0];

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
      speechRecRef.current?.stop();
    };
  }, []);

  const handleGenerateTailored = async () => {
    setGenLoading(true);
    setError(null);
    try {
      const res = await generateTailoredQuestionsApi({
        resumeText,
        targetRoleId,
        missingSkills,
        apiKey,
      });
      const built: InterviewQuestion[] = res.questions.map((q, idx) => ({
        id: `custom_${Date.now()}_${idx}`,
        role: targetRoleId,
        category: q.category || 'technical',
        difficulty: q.difficulty || 'medium',
        question: q.question,
        expected_concepts: q.expected_concepts || [],
      }));
      setCustomQuestions(built);
      setGenProvider(res.provider);
      if (built[0]) onSelectQuestion(built[0]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not generate tailored questions.');
    } finally {
      setGenLoading(false);
    }
  };

  const startRecording = async () => {
    setError(null);
    setAudioBlob(null);
    setAudioName('');
    setElapsedSec(0);
    try {
      const session = await startWavRecording();
      recorderRef.current = session;
      setRecording(true);

      const started = Date.now();
      timerRef.current = window.setInterval(() => {
        setElapsedSec(Math.floor((Date.now() - started) / 1000));
        setMicLevel(session.getLevel());
      }, 120);

      // Optional browser live SpeechRecognition transcription
      const SpeechRec =
        (window as unknown as { SpeechRecognition?: new () => unknown; webkitSpeechRecognition?: new () => unknown })
          .SpeechRecognition ||
        (window as unknown as { webkitSpeechRecognition?: new () => unknown }).webkitSpeechRecognition;

      if (SpeechRec) {
        const rec = new SpeechRec() as {
          continuous: boolean;
          interimResults: boolean;
          lang: string;
          onresult: (ev: { results: ArrayLike<ArrayLike<{ transcript: string }> & { isFinal: boolean }> }) => void;
          onerror: () => void;
          start: () => void;
          stop: () => void;
        };
        rec.continuous = true;
        rec.interimResults = true;
        rec.lang = 'en-US';
        const baseText = answerText ? `${answerText.trim()} ` : '';
        rec.onresult = (event) => {
          let transcript = '';
          for (let i = 0; i < event.results.length; i++) {
            transcript += event.results[i][0].transcript + ' ';
          }
          setAnswerText((baseText + transcript).trim());
        };
        rec.onerror = () => {};
        rec.start();
        speechRecRef.current = rec;
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? `Microphone error: ${err.message}. You can still upload a .wav file or type your answer.`
          : 'Unable to access microphone.',
      );
    }
  };

  const stopRecording = async () => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    speechRecRef.current?.stop();
    speechRecRef.current = null;
    setRecording(false);
    setMicLevel(0);

    if (recorderRef.current) {
      const { blob, durationSeconds } = await recorderRef.current.stop();
      recorderRef.current = null;
      setAudioBlob(blob);
      setAudioName(`voice_recording_${Math.round(durationSeconds)}s.wav`);
      setAudioDuration(durationSeconds);
    }
  };

  const handleEvaluate = async () => {
    if (!activeQuestion) return;
    setError(null);
    setLoading(true);
    try {
      const res = await evaluateInterviewApi({
        questionText: activeQuestion.question,
        answerText,
        questionId: activeQuestion.id.startsWith('custom_') ? '' : activeQuestion.id,
        category: activeQuestion.category,
        targetRoleId,
        durationSeconds: audioDuration,
        audioBlob,
        audioFileName: audioName || 'recording.wav',
        apiKey,
      });
      setEvaluation(res);
      onEvaluated();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Interview evaluation failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {error && <div className="alert-error">{error}</div>}

      <div className="grid-2">
        {/* Left: Question Selector */}
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 12 }}>
            <h3 className="card-title" style={{ margin: 0 }}>
              <Bot size={18} color="#818cf8" /> Question Bank &amp; Resume Generator
            </h3>
            <button
              className="btn btn-secondary"
              style={{ padding: '7px 12px', fontSize: '0.78rem' }}
              onClick={handleGenerateTailored}
              disabled={genLoading}
            >
              <Wand2 size={14} />
              {genLoading ? 'Generating...' : 'Generate Resume-Tailored Questions'}
            </button>
          </div>

          {genProvider && (
            <div style={{ fontSize: '0.75rem', color: '#6ee7b7', marginBottom: 8 }}>
              Tailored questions generated via <span className="mono">{genProvider}</span>
            </div>
          )}

          <div className="chip-wrap" style={{ marginBottom: 12 }}>
            {['all', 'behavioral', 'technical', 'system_design'].map((cat) => (
              <button
                key={cat}
                className={`chip ${categoryFilter === cat ? 'chip-indigo' : ''}`}
                style={{ cursor: 'pointer' }}
                onClick={() => setCategoryFilter(cat)}
              >
                {cat.replace('_', ' ')}
              </button>
            ))}
          </div>

          <div className="scroll-list">
            {filteredQuestions.map((q) => {
              const isSelected = activeQuestion?.id === q.id;
              return (
                <button
                  key={q.id}
                  onClick={() => {
                    onSelectQuestion(q);
                    setEvaluation(null);
                  }}
                  style={{
                    textAlign: 'left',
                    padding: 12,
                    borderRadius: 12,
                    cursor: 'pointer',
                    background: isSelected ? 'var(--accent-soft)' : 'var(--bg-elevated)',
                    border: `1px solid ${isSelected ? 'var(--border-strong)' : 'var(--border)'}`,
                    color: 'var(--text-primary)',
                    fontFamily: 'inherit',
                  }}
                >
                  <div style={{ display: 'flex', gap: 6, marginBottom: 6, alignItems: 'center' }}>
                    <span className="chip chip-indigo">{q.category}</span>
                    <span className="chip">{q.difficulty}</span>
                    {q.id.startsWith('custom_') && <span className="chip chip-green">resume-tailored</span>}
                  </div>
                  <div style={{ fontSize: '0.86rem', lineHeight: 1.45 }}>{q.question}</div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Right: Answer & Speech Studio */}
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
            <h3 className="card-title" style={{ margin: 0 }}>
              <Mic size={18} color="#10b981" /> Multi-Modal Answer Studio
            </h3>
            <button
              className="btn btn-secondary"
              style={{ padding: '6px 11px', fontSize: '0.76rem' }}
              onClick={() => {
                const cat = activeQuestion?.category || 'behavioral';
                setAnswerText(SAMPLE_ANSWERS[cat] || SAMPLE_ANSWERS.behavioral);
              }}
            >
              Load Sample Answer
            </button>
          </div>

          {activeQuestion && (
            <div
              style={{
                padding: 12,
                borderRadius: 12,
                background: 'rgba(99, 102, 241, 0.08)',
                border: '1px solid var(--border-strong)',
                marginBottom: 14,
              }}
            >
              <div style={{ fontSize: '0.74rem', color: '#a5b4fc', fontWeight: 700, marginBottom: 4 }}>
                ACTIVE PROMPT • {activeQuestion.category.toUpperCase()}
              </div>
              <div style={{ fontSize: '0.92rem', fontWeight: 600, lineHeight: 1.45 }}>
                {activeQuestion.question}
              </div>
            </div>
          )}

          {/* Audio Controls */}
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              gap: 10,
              padding: 12,
              borderRadius: 12,
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border)',
              marginBottom: 12,
            }}
          >
            {!recording ? (
              <button className="btn btn-emerald" onClick={startRecording}>
                <Mic size={16} /> Record Voice (WAV)
              </button>
            ) : (
              <button className="btn btn-danger" onClick={stopRecording}>
                <Square size={15} /> Stop ({elapsedSec}s)
              </button>
            )}

            <button className="btn btn-secondary" onClick={() => wavInputRef.current?.click()}>
              <Upload size={15} /> Upload .WAV
            </button>
            <input
              ref={wavInputRef}
              type="file"
              accept=".wav,audio/wav"
              style={{ display: 'none' }}
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) {
                  setAudioBlob(f);
                  setAudioName(f.name);
                  setAudioDuration(undefined);
                }
              }}
            />

            {recording && (
              <div style={{ flex: 1, minWidth: 110 }}>
                <div className="progress-track">
                  <div
                    className="progress-fill"
                    style={{
                      width: `${Math.round(micLevel * 100)}%`,
                      background: 'linear-gradient(90deg, #10b981, #f59e0b)',
                    }}
                  />
                </div>
              </div>
            )}

            {audioName && !recording && (
              <span className="chip chip-green">
                <AudioWaveform size={13} /> {audioName}
              </span>
            )}
          </div>

          <label className="label">
            Answer Transcript (auto-fills during mic recording in Chrome/Edge, or type/edit directly)
          </label>
          <textarea
            className="textarea"
            rows={7}
            value={answerText}
            onChange={(e) => setAnswerText(e.target.value)}
            placeholder="Structure behavioral stories with STAR (Situation, Task, Action, Result) or explain technical trade-offs clearly..."
          />

          <button
            className="btn btn-primary"
            style={{ width: '100%', marginTop: 12 }}
            onClick={handleEvaluate}
            disabled={loading || (!answerText.trim() && !audioBlob)}
          >
            <Send size={16} />
            {loading ? 'Analyzing NLP, STAR & Speech Signals...' : 'Evaluate Answer & Delivery'}
          </button>
        </div>
      </div>

      {/* Multi-Modal Evaluation Report */}
      {evaluation && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="grid-2">
            {/* NLP & STAR Card */}
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
                <h3 className="card-title" style={{ margin: 0 }}>
                  NLP Content &amp; STAR Evaluation
                </h3>
                <span className="chip chip-indigo">{evaluation.nlp_evaluation.word_count} words</span>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: 22, flexWrap: 'wrap', marginBottom: 16 }}>
                <ScoreRing score={evaluation.nlp_evaluation.overall_score} label="Content Score" size={118} />
                <div style={{ flex: 1, minWidth: 200, display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {[
                    { label: 'STAR Structure Quality', val: evaluation.nlp_evaluation.subscores.star_structure },
                    { label: 'Technical Relevance', val: evaluation.nlp_evaluation.subscores.technical_relevance },
                    { label: 'Clarity & Ownership', val: evaluation.nlp_evaluation.subscores.clarity_confidence },
                    { label: 'Concept Coverage', val: evaluation.nlp_evaluation.subscores.concept_coverage_pct },
                  ].map((s) => (
                    <div key={s.label}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: 3 }}>
                        <span style={{ color: 'var(--text-secondary)' }}>{s.label}</span>
                        <span className="mono">{s.val}%</span>
                      </div>
                      <div className="progress-track">
                        <div className="progress-fill" style={{ width: `${Math.min(100, s.val)}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="label">STAR Completeness ({evaluation.nlp_evaluation.star_completeness_count}/4)</div>
              <div className="grid-4" style={{ marginBottom: 14 }}>
                {(['situation', 'task', 'action', 'result'] as const).map((comp) => {
                  const info = evaluation.nlp_evaluation.star_breakdown[comp];
                  return (
                    <div
                      key={comp}
                      style={{
                        padding: 10,
                        borderRadius: 10,
                        background: info?.present ? 'var(--emerald-soft)' : 'var(--bg-elevated)',
                        border: `1px solid ${info?.present ? 'rgba(16,185,129,0.4)' : 'var(--border)'}`,
                        textAlign: 'center',
                      }}
                    >
                      <div style={{ fontSize: '0.78rem', fontWeight: 700, textTransform: 'uppercase' }}>{comp}</div>
                      <div className="mono" style={{ fontSize: '0.75rem', color: info?.present ? '#6ee7b7' : 'var(--text-muted)' }}>
                        {info?.present ? 'Detected' : 'Missing'} ({info?.confidence_pct ?? 0}%)
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="label">Concept Anchors Covered vs Missed</div>
              <div className="chip-wrap">
                {evaluation.nlp_evaluation.covered_concepts.map((c) => (
                  <span key={c} className="chip chip-green"><Check size={12} /> {c}</span>
                ))}
                {evaluation.nlp_evaluation.missed_concepts.slice(0, 6).map((c) => (
                  <span key={c} className="chip chip-amber">+ {c}</span>
                ))}
              </div>
            </div>

            {/* Speech DSP Card */}
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
                <h3 className="card-title" style={{ margin: 0 }}>
                  <AudioWaveform size={18} color="#06b6d4" /> Speech Delivery &amp; Acoustic DSP
                </h3>
                <span className="chip chip-indigo">
                  {evaluation.speech_analysis.audio_analyzed ? 'Live WAV DSP' : 'Transcript Fluency'}
                </span>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: 22, flexWrap: 'wrap', marginBottom: 14 }}>
                <ScoreRing
                  score={evaluation.speech_analysis.confidence_score}
                  label={evaluation.speech_analysis.delivery_tier}
                  size={118}
                  color="#06b6d4"
                />
                <div className="grid-2" style={{ flex: 1, minWidth: 220, gap: 10 }}>
                  <div className="kpi-card" style={{ padding: 11 }}>
                    <div className="kpi-label">Speaking Pace</div>
                    <div className="mono" style={{ fontSize: '1.15rem', fontWeight: 700 }}>
                      {evaluation.speech_analysis.metrics.wpm} WPM
                    </div>
                  </div>
                  <div className="kpi-card" style={{ padding: 11 }}>
                    <div className="kpi-label">Filler Disfluencies</div>
                    <div className="mono" style={{ fontSize: '1.15rem', fontWeight: 700 }}>
                      {evaluation.speech_analysis.metrics.filler_count} ({evaluation.speech_analysis.metrics.filler_rate_per_min}/m)
                    </div>
                  </div>
                  <div className="kpi-card" style={{ padding: 11 }}>
                    <div className="kpi-label">Pause Ratio</div>
                    <div className="mono" style={{ fontSize: '1.15rem', fontWeight: 700 }}>
                      {evaluation.speech_analysis.metrics.pause_ratio_pct !== null
                        ? `${evaluation.speech_analysis.metrics.pause_ratio_pct}%`
                        : 'Mic/WAV only'}
                    </div>
                  </div>
                  <div className="kpi-card" style={{ padding: 11 }}>
                    <div className="kpi-label">Pitch Variety (F0 Std)</div>
                    <div className="mono" style={{ fontSize: '1.15rem', fontWeight: 700 }}>
                      {evaluation.speech_analysis.metrics.pitch_std_hz !== null
                        ? `${evaluation.speech_analysis.metrics.pitch_std_hz} Hz`
                        : 'Mic/WAV only'}
                    </div>
                  </div>
                </div>
              </div>

              {evaluation.speech_analysis.energy_envelope.length > 0 && (
                <div style={{ marginBottom: 12 }}>
                  <div className="label">Acoustic RMS Energy Envelope</div>
                  <div style={{ display: 'flex', alignItems: 'flex-end', gap: 3, height: 48, padding: '4px 0' }}>
                    {evaluation.speech_analysis.energy_envelope.map((val, i) => (
                      <div
                        key={i}
                        style={{
                          flex: 1,
                          height: `${Math.max(10, Math.min(100, val * 280))}%`,
                          borderRadius: 3,
                          background: 'linear-gradient(180deg, #06b6d4, #6366f1)',
                        }}
                      />
                    ))}
                  </div>
                </div>
              )}

              <div className="label">Vocal &amp; Pacing Coaching</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {evaluation.speech_analysis.coaching_tips.map((tip, i) => (
                  <div key={i} style={{ fontSize: '0.83rem', color: 'var(--text-secondary)' }}>
                    • {tip}
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* GenAI Coaching & Rewrite */}
          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <h3 className="card-title" style={{ margin: 0 }}>
                <Sparkles size={18} color="#a5b4fc" /> AI Coach Feedback, Upgraded Rewrite &amp; Next Probe
              </h3>
              <span className="chip chip-indigo">Engine: {evaluation.coaching.provider}</span>
            </div>

            <div className="grid-2">
              <div style={{ padding: 14, borderRadius: 12, background: 'var(--bg-elevated)', border: '1px solid var(--border)' }}>
                <div className="label">Executive Critique</div>
                <p style={{ margin: '0 0 12px', fontSize: '0.88rem', lineHeight: 1.55 }}>
                  {evaluation.coaching.executive_feedback}
                </p>
                <div className="label">Probing Follow-Up Question</div>
                <p style={{ margin: '0 0 10px', fontSize: '0.86rem', color: '#c7d2fe', lineHeight: 1.45 }}>
                  “{evaluation.coaching.follow_up_question}”
                </p>
                <button
                  className="btn btn-secondary"
                  style={{ padding: '7px 12px', fontSize: '0.78rem' }}
                  onClick={() => {
                    onSelectQuestion({
                      id: `custom_followup_${Date.now()}`,
                      role: targetRoleId,
                      category: evaluation.nlp_evaluation.category,
                      difficulty: 'hard',
                      question: evaluation.coaching.follow_up_question,
                      expected_concepts: evaluation.nlp_evaluation.missed_concepts,
                    });
                    setAnswerText('');
                    setAudioBlob(null);
                    setAudioName('');
                    setEvaluation(null);
                  }}
                >
                  <RefreshCw size={14} /> Answer This Follow-Up
                </button>
              </div>

              <div style={{ padding: 14, borderRadius: 12, background: 'rgba(16,185,129,0.08)', border: '1px solid rgba(16,185,129,0.28)' }}>
                <div className="label" style={{ color: '#6ee7b7' }}>Upgraded High-Impact Rewrite</div>
                <p style={{ margin: 0, fontSize: '0.87rem', lineHeight: 1.6, color: '#ecfdf5' }}>
                  {evaluation.coaching.rewritten_answer}
                </p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
