# PrepPulse AI — AI Interview Coach + Resume Analyzer

An end-to-end portfolio platform combining **NLP**, **Acoustic Speech Signal Processing (DSP)**, **Hybrid Recommendation Systems**, **GenAI Coaching**, and **Full-Stack Web Development** (FastAPI + React/TypeScript + SQLite).

## Architecture & AI/ML Engines

| Module | File | Techniques & Trained Models |
| :--- | :--- | :--- |
| **Model Training Pipeline** | [train_models.py](backend/ml/train_models.py) | Trains & persists 4 `scikit-learn` artifacts in `backend/artifacts/` with cross-validated evaluation metrics |
| **Resume Analyzer & ATS** | [resume_analyzer.py](backend/ml/resume_analyzer.py) | PDF/DOCX/TXT extraction, skill taxonomy matcher, TF-IDF + LogisticRegression role classifier (95.0% CV accuracy), TruncatedSVD semantic similarity, XYZ bullet audit |
| **Speech DSP Analyzer** | [speech_analyzer.py](backend/ml/speech_analyzer.py) | 16-bit PCM WAV RMS Voice Activity Detection, pause ratio & hesitation count, autocorrelation F0 pitch contour (`pitch_std_hz`, semitone range), filler-word rate, RandomForest + GradientBoosting delivery scoring (95.8% accuracy, R² 0.94) |
| **NLP Answer & STAR Evaluator** | [nlp_evaluator.py](backend/ml/nlp_evaluator.py) | 4x `FeatureUnion[TF-IDF, StarLinguisticFeatures]` + LogisticRegression STAR classifiers (92.6%–98.2% CV accuracy) + Ridge quality regressor (4.89 MAE, R² 0.93) |
| **Hybrid Recommender** | [recommender.py](backend/ml/recommender.py) | Combines TF-IDF + 20-D TruncatedSVD latent skill similarity with resume skill gaps, weak STAR dimensions, and speech disfluency triggers |
| **GenAI Coach** | [genai_coach.py](backend/ml/genai_coach.py) | Supports Google Gemini (`GEMINI_API_KEY`) and OpenAI (`OPENAI_API_KEY`) with automatic offline NLP coaching fallback |
| **Persistence & API** | [main.py](backend/main.py), [database.py](backend/database.py) | FastAPI REST API + SQLite (`backend/artifacts/coach.db`) tracking readiness trends |
| **Web Frontend** | [App.tsx](frontend/src/App.tsx) | React 19 + TypeScript + Vite dashboard, Web Audio 16kHz WAV recorder + live SpeechRecognition transcript, SVG charts, and Model Cards |

## Quick Start

### 1. Train ML Models & Start Backend (FastAPI)
```powershell
python -m pip install -r requirements.txt
python -m backend.ml.train_models
python -m uvicorn backend.main:app --reload --port 8000
```

### 2. Start Frontend (React + Vite)
```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```
Open `http://localhost:5173` (Vite automatically proxies `/api/*` to `http://127.0.0.1:8000`).

### 3. Run Automated Tests
```powershell
python -m pytest -v
```
