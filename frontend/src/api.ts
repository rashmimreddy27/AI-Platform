import type {
  AnalyticsSummary,
  InterviewEvaluationResponse,
  InterviewQuestion,
  ModelMetricsReport,
  RecommendationsResponse,
  ResumeAnalysisResult,
  RoleProfile,
} from './types';

const API_BASE = '/api';

async function handleJson<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = `Request failed (${resp.status})`;
    try {
      const data = await resp.json();
      if (data?.detail) detail = String(data.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return resp.json() as Promise<T>;
}

export async function fetchRoles(): Promise<RoleProfile[]> {
  const data = await handleJson<{ roles: RoleProfile[] }>(await fetch(`${API_BASE}/roles`));
  return data.roles;
}

export async function fetchQuestions(role?: string, category?: string): Promise<InterviewQuestion[]> {
  const params = new URLSearchParams();
  if (role) params.set('role', role);
  if (category) params.set('category', category);
  const qs = params.toString() ? `?${params.toString()}` : '';
  const data = await handleJson<{ questions: InterviewQuestion[] }>(await fetch(`${API_BASE}/questions${qs}`));
  return data.questions;
}

export async function analyzeResumeApi(payload: {
  targetRoleId: string;
  jobDescription: string;
  resumeText: string;
  file?: File | null;
}): Promise<ResumeAnalysisResult> {
  const form = new FormData();
  form.append('target_role_id', payload.targetRoleId);
  form.append('job_description', payload.jobDescription);
  form.append('resume_text', payload.resumeText);
  if (payload.file) {
    form.append('file', payload.file);
  }
  return handleJson<ResumeAnalysisResult>(
    await fetch(`${API_BASE}/resume/analyze`, { method: 'POST', body: form }),
  );
}

export async function generateTailoredQuestionsApi(payload: {
  resumeText: string;
  targetRoleId: string;
  missingSkills: string[];
  apiKey?: string;
}): Promise<{ provider: string; questions: Array<Omit<InterviewQuestion, 'id' | 'role'>> }> {
  return handleJson(
    await fetch(`${API_BASE}/interview/generate-questions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        resume_text: payload.resumeText,
        target_role_id: payload.targetRoleId,
        missing_skills: payload.missingSkills,
        api_key: payload.apiKey || null,
      }),
    }),
  );
}

export async function evaluateInterviewApi(payload: {
  questionText: string;
  answerText: string;
  questionId?: string;
  category: string;
  targetRoleId: string;
  durationSeconds?: number;
  audioBlob?: Blob | null;
  audioFileName?: string;
  apiKey?: string;
}): Promise<InterviewEvaluationResponse> {
  const form = new FormData();
  form.append('question_text', payload.questionText);
  form.append('answer_text', payload.answerText);
  form.append('question_id', payload.questionId || '');
  form.append('category', payload.category);
  form.append('target_role_id', payload.targetRoleId);
  if (payload.durationSeconds !== undefined) {
    form.append('duration_seconds', String(payload.durationSeconds));
  }
  if (payload.apiKey) {
    form.append('api_key', payload.apiKey);
  }
  if (payload.audioBlob) {
    form.append('audio_file', payload.audioBlob, payload.audioFileName || 'recording.wav');
  }
  return handleJson<InterviewEvaluationResponse>(
    await fetch(`${API_BASE}/interview/evaluate`, { method: 'POST', body: form }),
  );
}

export async function fetchRecommendations(targetRoleId: string): Promise<RecommendationsResponse> {
  return handleJson<RecommendationsResponse>(
    await fetch(`${API_BASE}/recommendations?target_role_id=${encodeURIComponent(targetRoleId)}`),
  );
}

export async function fetchAnalytics(): Promise<AnalyticsSummary> {
  return handleJson<AnalyticsSummary>(await fetch(`${API_BASE}/analytics`));
}

export async function fetchModelMetrics(): Promise<ModelMetricsReport> {
  return handleJson<ModelMetricsReport>(await fetch(`${API_BASE}/models/metrics`));
}

export async function retrainModelsApi(): Promise<ModelMetricsReport> {
  return handleJson<ModelMetricsReport>(await fetch(`${API_BASE}/models/retrain`, { method: 'POST' }));
}
