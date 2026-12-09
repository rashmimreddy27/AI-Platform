"""Curated domain knowledge base, skill taxonomy, role profiles, interview question bank,
learning resources, and training corpora for the AI Interview Coach + Resume Analyzer.
"""

from __future__ import annotations

SKILL_TAXONOMY: dict[str, list[str]] = {
    "programming_languages": [
        "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang",
        "rust", "sql", "r", "scala", "kotlin", "swift",
    ],
    "web_frontend": [
        "react", "next.js", "nextjs", "vue", "angular", "html", "css", "tailwind",
        "tailwindcss", "redux", "vite", "webpack", "accessibility", "responsive design",
    ],
    "web_backend": [
        "fastapi", "django", "flask", "node.js", "nodejs", "express", "spring boot",
        "graphql", "rest api", "restful", "grpc", "microservices", "websockets",
    ],
    "ml_nlp_genai": [
        "machine learning", "deep learning", "nlp", "natural language processing",
        "scikit-learn", "sklearn", "pytorch", "tensorflow", "keras", "transformers",
        "hugging face", "llm", "genai", "generative ai", "rag", "langchain",
        "prompt engineering", "embeddings", "vector database", "spacy", "nltk",
        "tf-idf", "bert", "fine-tuning", "recommendation system", "collaborative filtering",
    ],
    "data_science_analytics": [
        "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly", "tableau",
        "power bi", "a/b testing", "statistics", "hypothesis testing", "feature engineering",
        "data cleaning", "eda", "exploratory data analysis", "spark", "pyspark",
    ],
    "databases_storage": [
        "postgresql", "mysql", "mongodb", "redis", "sqlite", "elasticsearch",
        "dynamodb", "cassandra", "pinecone", "faiss", "chromadb",
    ],
    "cloud_devops": [
        "aws", "gcp", "azure", "docker", "kubernetes", "ci/cd", "github actions",
        "terraform", "linux", "nginx", "prometheus", "grafana", "serverless",
    ],
    "cs_fundamentals": [
        "data structures", "algorithms", "oop", "object-oriented programming",
        "system design", "distributed systems", "concurrency", "multithreading",
        "operating systems", "computer networks", "git", "unit testing", "pytest",
    ],
}

ALL_SKILLS: list[str] = sorted({s for skills in SKILL_TAXONOMY.values() for s in skills})

ACTION_VERBS: list[str] = [
    "architected", "accelerated", "automated", "built", "collaborated", "created",
    "decreased", "delivered", "deployed", "designed", "developed", "engineered",
    "enhanced", "established", "evaluated", "executed", "expanded", "implemented",
    "improved", "increased", "initiated", "integrated", "launched", "led",
    "mentored", "migrated", "modeled", "optimized", "orchestrated", "pioneered",
    "reduced", "refactored", "researched", "resolved", "scaled", "shipped",
    "simplified", "spearheaded", "streamlined", "trained", "tuned", "validated",
]

WEAK_PHRASES: list[str] = [
    "responsible for", "worked on", "helped with", "assisted in", "tried to",
    "duties included", "participated in", "tasked with", "familiar with",
]

FILLER_WORDS: list[str] = [
    "um", "uh", "erm", "ah", "like", "you know", "basically", "actually",
    "literally", "sort of", "kind of", "i mean", "right", "so yeah", "stuff like that",
]

HEDGING_PHRASES: list[str] = [
    "i think", "maybe", "probably", "kind of", "sort of", "i guess", "just",
    "a little bit", "not sure if", "hopefully", "tried to",
]

ROLE_PROFILES: list[dict] = [
    {
        "id": "ml_ai_engineer",
        "title": "ML / AI Engineer",
        "level": "Intern / New Grad",
        "core_skills": [
            "python", "machine learning", "deep learning", "nlp", "scikit-learn",
            "pytorch", "llm", "rag", "fastapi", "docker", "pandas", "numpy", "git",
        ],
        "bonus_skills": [
            "transformers", "hugging face", "langchain", "vector database", "faiss",
            "embeddings", "recommendation system", "aws", "kubernetes", "pytest",
        ],
        "sample_jd": (
            "We are hiring an AI/ML Engineer Intern to build production NLP, speech, and "
            "GenAI applications. Required: Python, scikit-learn, PyTorch or TensorFlow, "
            "NLP (embeddings, TF-IDF, transformers), RAG/LLM pipelines, FastAPI, Docker, "
            "and strong data structures & algorithms. Experience with recommendation systems, "
            "vector databases (FAISS/ChromaDB), and automated evaluation is a plus."
        ),
    },
    {
        "id": "backend_engineer",
        "title": "Backend Software Engineer",
        "level": "Intern / New Grad",
        "core_skills": [
            "python", "java", "go", "sql", "postgresql", "rest api", "fastapi",
            "django", "docker", "redis", "data structures", "algorithms", "git", "unit testing",
        ],
        "bonus_skills": [
            "microservices", "kubernetes", "aws", "ci/cd", "system design",
            "grpc", "mongodb", "linux", "pytest", "websockets",
        ],
        "sample_jd": (
            "Looking for a Backend Software Engineer (Intern/SDE-1) skilled in Python, Java, "
            "or Go to design scalable REST APIs and microservices. Must have strong SQL "
            "(PostgreSQL/MySQL), Redis caching, Docker, unit testing, and CS fundamentals "
            "(data structures, algorithms, system design). AWS and CI/CD experience preferred."
        ),
    },
    {
        "id": "fullstack_developer",
        "title": "Full-Stack Developer",
        "level": "Intern / New Grad",
        "core_skills": [
            "javascript", "typescript", "react", "node.js", "python", "fastapi",
            "html", "css", "tailwind", "sql", "postgresql", "rest api", "git",
        ],
        "bonus_skills": [
            "next.js", "docker", "mongodb", "redis", "websockets", "vite",
            "aws", "ci/cd", "unit testing", "graphql",
        ],
        "sample_jd": (
            "Seeking a Full-Stack Developer to ship end-to-end web products using React, "
            "TypeScript, Tailwind CSS, and Node.js or Python/FastAPI backends. Strong grasp "
            "of REST APIs, SQL databases (PostgreSQL), responsive UI, Git, and automated testing."
        ),
    },
    {
        "id": "data_scientist",
        "title": "Data Scientist",
        "level": "Intern / New Grad",
        "core_skills": [
            "python", "sql", "pandas", "numpy", "scipy", "scikit-learn",
            "statistics", "hypothesis testing", "a/b testing", "eda",
            "feature engineering", "machine learning",
        ],
        "bonus_skills": [
            "nlp", "recommendation system", "pyspark", "tableau", "power bi",
            "matplotlib", "seaborn", "deep learning", "aws",
        ],
        "sample_jd": (
            "Join our Data Science team to drive product decisions using SQL, Python, "
            "pandas, SciPy, and scikit-learn. Strong foundation in statistics, A/B testing, "
            "feature engineering, exploratory data analysis, and predictive modeling required."
        ),
    },
    {
        "id": "frontend_engineer",
        "title": "Frontend Engineer",
        "level": "Intern / New Grad",
        "core_skills": [
            "javascript", "typescript", "react", "html", "css", "tailwind",
            "vite", "rest api", "responsive design", "git", "accessibility",
        ],
        "bonus_skills": [
            "next.js", "redux", "graphql", "websockets", "unit testing",
            "ci/cd", "figma",
        ],
        "sample_jd": (
            "Hiring a Frontend Engineer passionate about high-craft web interfaces with React, "
            "TypeScript, Tailwind CSS, and modern build tools like Vite or Next.js. Focus on "
            "accessibility, state management, REST/WebSocket API integration, and performance."
        ),
    },
    {
        "id": "cloud_devops",
        "title": "Cloud / DevOps Engineer",
        "level": "Intern / New Grad",
        "core_skills": [
            "linux", "docker", "kubernetes", "aws", "ci/cd", "github actions",
            "terraform", "python", "git", "computer networks",
        ],
        "bonus_skills": [
            "prometheus", "grafana", "nginx", "gcp", "azure", "serverless", "postgresql",
        ],
        "sample_jd": (
            "Seeking a Cloud & DevOps Engineer to automate deployments and reliability tooling. "
            "Core stack: Linux, Docker, Kubernetes, AWS, Terraform, GitHub Actions CI/CD, "
            "Python scripting, networking fundamentals, and observability (Prometheus/Grafana)."
        ),
    },
]

INTERVIEW_QUESTIONS: list[dict] = [
    {
        "id": "q_ml_1",
        "role": "ml_ai_engineer",
        "category": "technical",
        "difficulty": "medium",
        "question": "How would you design a hybrid recommendation system for an interview prep platform when user interaction history is sparse (cold-start problem)?",
        "expected_concepts": [
            "content-based filtering", "collaborative filtering", "cold-start", "tf-idf",
            "embeddings", "cosine similarity", "hybrid", "skill gap", "matrix factorization",
        ],
        "ideal_outline": (
            "Start with content-based filtering using candidate skills, resume embeddings, and "
            "question metadata (TF-IDF/SVD + cosine similarity) to solve cold start. Blend in "
            "collaborative signals or implicit feedback (completion rate, score improvement) as "
            "sessions accumulate, using a weighted hybrid ranker and diversity/exploration penalty."
        ),
    },
    {
        "id": "q_ml_2",
        "role": "ml_ai_engineer",
        "category": "technical",
        "difficulty": "easy",
        "question": "Compare TF-IDF with dense transformer embeddings for resume-to-job-description matching. When would you combine both?",
        "expected_concepts": [
            "lexical", "exact match", "semantic", "synonym", "out-of-vocabulary",
            "cosine similarity", "latency", "hybrid retrieval", "ats",
        ],
        "ideal_outline": (
            "TF-IDF excels at exact ATS keyword matching (e.g., 'FastAPI', 'PyTorch') with "
            "low latency and full interpretability. Dense embeddings capture semantic equivalence "
            "('ML pipeline' ~ 'predictive modeling'). Combining them via weighted reciprocal rank "
            "fusion or linear score blending maximizes both recall and precision."
        ),
    },
    {
        "id": "q_ml_3",
        "role": "ml_ai_engineer",
        "category": "technical",
        "difficulty": "hard",
        "question": "How do you evaluate a RAG or GenAI interview coaching pipeline for hallucination, relevance, and latency in production?",
        "expected_concepts": [
            "faithfulness", "groundedness", "retrieval recall", "precision", "hallucination",
            "latency", "llm-as-judge", "rubric", "regression", "fallback",
        ],
        "ideal_outline": (
            "Separate retrieval metrics (Recall@k, MRR) from generation metrics (faithfulness to "
            "retrieved context, rubric adherence, LLM-as-judge + human calibration). Track p95 "
            "latency, token cost, and deterministic fallbacks when APIs fail or confidence is low."
        ),
    },
    {
        "id": "q_ml_4",
        "role": "ml_ai_engineer",
        "category": "technical",
        "difficulty": "medium",
        "question": "Explain how you extract acoustic speech features from raw audio to measure speaking pace, pauses, and vocal confidence.",
        "expected_concepts": [
            "rms energy", "vad", "voice activity", "zero crossing", "pitch", "f0",
            "autocorrelation", "wpm", "silence ratio", "sampling rate",
        ],
        "ideal_outline": (
            "Normalize 16kHz PCM audio, frame into 20-30ms windows, compute RMS energy for voice "
            "activity detection to segment speech vs pauses, estimate fundamental frequency (F0) "
            "via autocorrelation/FFT to measure pitch variance (monotone vs expressive), and combine "
            "syllable/word counts with active speech duration for WPM."
        ),
    },
    {
        "id": "q_beh_1",
        "role": "general",
        "category": "behavioral",
        "difficulty": "easy",
        "question": "Tell me about a challenging bug or technical bottleneck you resolved in a project. How did you diagnose and fix it?",
        "expected_concepts": [
            "situation", "task", "action", "result", "root cause", "profiling",
            "metrics", "latency", "improved", "learned",
        ],
        "ideal_outline": (
            "Use STAR: describe the context and stakes (Situation/Task), walk through systematic "
            "hypothesis testing, profiling, and the fix you implemented (Action), and quantify "
            "the measurable impact in latency, accuracy, or reliability (Result)."
        ),
    },
    {
        "id": "q_beh_2",
        "role": "general",
        "category": "behavioral",
        "difficulty": "medium",
        "question": "Describe a time you had to learn a completely new technology under a tight deadline. What was your approach?",
        "expected_concepts": [
            "deadline", "prioritized", "documentation", "prototype", "delivered",
            "trade-off", "feedback", "outcome", "impact",
        ],
        "ideal_outline": (
            "Frame the deadline and goal (S/T), explain how you scoped MVP requirements, built a "
            "minimal prototype, validated edge cases (A), and shipped on schedule with concrete "
            "outcomes (R)."
        ),
    },
    {
        "id": "q_beh_3",
        "role": "general",
        "category": "behavioral",
        "difficulty": "medium",
        "question": "Tell me about a disagreement you had with a teammate on an engineering or design decision. How did you resolve it?",
        "expected_concepts": [
            "perspective", "data", "benchmark", "trade-off", "compromise",
            "aligned", "outcome", "team",
        ],
        "ideal_outline": (
            "Focus on empathy and objectivity: state both viewpoints fairly, describe how you "
            "compared trade-offs using benchmarks or prototypes rather than ego, and share the "
            "positive team outcome."
        ),
    },
    {
        "id": "q_beh_4",
        "role": "general",
        "category": "behavioral",
        "difficulty": "hard",
        "question": "Tell me about a project that initially failed or missed expectations. What did you change afterward?",
        "expected_concepts": [
            "ownership", "mistake", "postmortem", "root cause", "iterated",
            "improved", "metric", "prevention",
        ],
        "ideal_outline": (
            "Take clear ownership without blaming others, analyze why it missed the mark, detail "
            "the concrete corrective actions and guardrails added, and highlight the measurable "
            "turnaround."
        ),
    },
    {
        "id": "q_be_1",
        "role": "backend_engineer",
        "category": "system_design",
        "difficulty": "medium",
        "question": "Design an API rate limiter and job queue for an AI audio-processing backend that handles bursty traffic.",
        "expected_concepts": [
            "token bucket", "sliding window", "redis", "queue", "worker",
            "backpressure", "idempotency", "async", "429", "retry",
        ],
        "ideal_outline": (
            "Use Redis-backed token bucket or sliding-window rate limiting at the API gateway "
            "(returning 429 + Retry-After), decouple heavy audio/ML inference with an async task "
            "queue, enforce idempotency keys, and scale stateless workers based on queue depth."
        ),
    },
    {
        "id": "q_be_2",
        "role": "backend_engineer",
        "category": "technical",
        "difficulty": "easy",
        "question": "How do database indexes work, and when can adding an index actually hurt performance?",
        "expected_concepts": [
            "b-tree", "hash", "read", "write amplification", "insert", "update",
            "cardinality", "composite index", "query plan", "explain",
        ],
        "ideal_outline": (
            "B-tree indexes speed up O(log N) lookups, range scans, and sorting, but add storage "
            "overhead and slow down INSERT/UPDATE/DELETE operations due to index maintenance. "
            "Low-cardinality columns or write-heavy tables suffer when over-indexed."
        ),
    },
    {
        "id": "q_be_3",
        "role": "backend_engineer",
        "category": "technical",
        "difficulty": "medium",
        "question": "Explain the difference between authentication and authorization, and how you secure JWT-based APIs.",
        "expected_concepts": [
            "identity", "permissions", "rbac", "jwt", "expiration", "refresh token",
            "https", "signature", "secret", "csrf", "httponly",
        ],
        "ideal_outline": (
            "Authentication verifies identity (who you are); authorization checks permissions "
            "(RBAC/ABAC). Secure JWTs with short access-token TTLs, HttpOnly Secure cookies or "
            "rotating refresh tokens, strong asymmetric/HMAC signing, and strict audience/issuer checks."
        ),
    },
    {
        "id": "q_fs_1",
        "role": "fullstack_developer",
        "category": "technical",
        "difficulty": "medium",
        "question": "How would you stream real-time speech transcription and AI feedback from a Python backend to a React UI smoothly?",
        "expected_concepts": [
            "websocket", "server-sent events", "sse", "streaming", "chunk",
            "state", "reconnection", "debounce", "backpressure",
        ],
        "ideal_outline": (
            "Use WebSockets for bidirectional audio streaming or SSE for unidirectional token/feedback "
            "streaming. Buffer audio frames client-side, manage reconnection with exponential backoff, "
            "and batch React state updates cleanly to avoid UI jank."
        ),
    },
    {
        "id": "q_fs_2",
        "role": "fullstack_developer",
        "category": "technical",
        "difficulty": "easy",
        "question": "What causes unnecessary re-renders in React, and how do you profile and optimize a sluggish dashboard?",
        "expected_concepts": [
            "profiler", "memo", "usememo", "usecallback", "state colocation",
            "virtualization", "key", "reference equality",
        ],
        "ideal_outline": (
            "New object/callback references, overly broad context providers, and missing list "
            "virtualization cause extra renders. Measure first with React DevTools Profiler, "
            "colocate state, split contexts, and apply React.memo/useMemo selectively."
        ),
    },
    {
        "id": "q_ds_1",
        "role": "data_scientist",
        "category": "technical",
        "difficulty": "medium",
        "question": "Your classifier achieves 96% accuracy on an imbalanced dataset where only 3% of resumes are strong fits. Why is that misleading and what do you do?",
        "expected_concepts": [
            "class imbalance", "precision", "recall", "f1", "pr-auc", "roc-auc",
            "class weight", "smote", "threshold", "confusion matrix",
        ],
        "ideal_outline": (
            "A trivial majority classifier gets 97% accuracy. Switch to Precision-Recall AUC, "
            "F1-score, and calibrated probabilities; handle imbalance via class weights, stratified "
            "CV, threshold tuning based on business cost, or careful resampling."
        ),
    },
    {
        "id": "q_ds_2",
        "role": "data_scientist",
        "category": "technical",
        "difficulty": "medium",
        "question": "Walk me through designing an A/B test to measure whether AI-rewritten resume bullets increase recruiter callbacks.",
        "expected_concepts": [
            "hypothesis", "randomization", "sample size", "power", "p-value",
            "confidence interval", "novelty effect", "guardrail", "mde",
        ],
        "ideal_outline": (
            "Define primary metric (callback rate) and guardrails (time-to-apply, churn). Compute "
            "sample size from baseline conversion, MDE, 80% power, alpha=0.05. Randomize at user "
            "level to avoid spillover, check SRM, and run for full weekly cycles."
        ),
    },
    {
        "id": "q_fe_1",
        "role": "frontend_engineer",
        "category": "technical",
        "difficulty": "medium",
        "question": "How do you build an accessible, responsive audio recorder and analytics dashboard in React?",
        "expected_concepts": [
            "aria", "keyboard navigation", "contrast", "mediarecorder", "webaudio",
            "permissions", "responsive", "error boundary", "semantic html",
        ],
        "ideal_outline": (
            "Use semantic HTML and ARIA live regions for recording status, full keyboard focus "
            "management, high-contrast color tokens, graceful microphone permission fallbacks, "
            "and responsive grid/SVG charts."
        ),
    },
    {
        "id": "q_cd_1",
        "role": "cloud_devops",
        "category": "system_design",
        "difficulty": "medium",
        "question": "How would you containerize and deploy a FastAPI + React + ML model platform with zero-downtime updates?",
        "expected_concepts": [
            "multi-stage", "docker", "healthcheck", "rolling update", "blue-green",
            "ci/cd", "artifact", "environment", "nginx", "readiness probe",
        ],
        "ideal_outline": (
            "Use multi-stage Docker builds to keep images slim, bake or mount versioned ML model "
            "artifacts, expose /health and /ready probes, run tests in CI/CD, and deploy via "
            "rolling or blue-green updates behind a load balancer."
        ),
    },
]

LEARNING_RESOURCES: list[dict] = [
    {
        "id": "res_star_mastery",
        "title": "STAR Behavioral Storytelling Blueprint",
        "type": "Behavioral Drill",
        "duration_min": 20,
        "skills": ["star", "behavioral", "communication", "impact", "leadership"],
        "summary": "Structure answers into 15% Situation, 15% Task, 50% Action, and 20% quantified Result.",
        "action_steps": [
            "Replace 'we did' with 'I architected/implemented' to highlight personal ownership.",
            "Attach at least one concrete metric (latency %, users served, accuracy gain) to every Result.",
        ],
    },
    {
        "id": "res_speech_pacing",
        "title": "Vocal Pacing & Filler-Word Elimination Lab",
        "type": "Speech Coaching",
        "duration_min": 15,
        "skills": ["speech", "pacing", "wpm", "filler words", "confidence", "vocal variety"],
        "summary": "Target 125–155 WPM, replace 'um/uh/like' with deliberate 0.4s micro-pauses, and vary pitch on key takeaways.",
        "action_steps": [
            "Practice a 60-second project pitch while pausing silently instead of saying 'um' or 'basically'.",
            "Emphasize numbers and action verbs with slight upward/downward vocal inflection.",
        ],
    },
    {
        "id": "res_nlp_retrieval",
        "title": "Hybrid Search: TF-IDF + Dense Embeddings + Reranking",
        "type": "ML / NLP Deep Dive",
        "duration_min": 35,
        "skills": ["nlp", "tf-idf", "embeddings", "rag", "scikit-learn", "vector database", "llm"],
        "summary": "Master lexical vs semantic similarity, cosine ranking, and evaluation metrics (MRR, Recall@k).",
        "action_steps": [
            "Benchmark BM25/TF-IDF against sentence embeddings on domain queries.",
            "Implement Reciprocal Rank Fusion and log precision/recall trade-offs.",
        ],
    },
    {
        "id": "res_recsys",
        "title": "Production Recommendation Systems & Cold-Start Strategies",
        "type": "ML Systems",
        "duration_min": 40,
        "skills": ["recommendation system", "collaborative filtering", "svd", "cosine similarity", "machine learning"],
        "summary": "Design content-based, collaborative filtering, and two-stage retrieval + ranking pipelines.",
        "action_steps": [
            "Build a user-item skill embedding matrix using TruncatedSVD.",
            "Add explainable 'Why recommended' tags and diversity re-ranking.",
        ],
    },
    {
        "id": "res_sys_design",
        "title": "Scalable Backend & Async ML Inference Architecture",
        "type": "System Design",
        "duration_min": 45,
        "skills": ["system design", "redis", "docker", "fastapi", "microservices", "rest api", "postgresql"],
        "summary": "Design rate limiters, caching layers, async job queues, and fault-tolerant APIs.",
        "action_steps": [
            "Draw end-to-end request flow with bottlenecks, SLA targets, and caching invalidation.",
            "Compare synchronous FastAPI endpoints vs worker queues for heavy ML tasks.",
        ],
    },
    {
        "id": "res_resume_ats",
        "title": "ATS Resume Bullet Optimization (XYZ Formula)",
        "type": "Resume Clinic",
        "duration_min": 25,
        "skills": ["resume", "ats", "action verbs", "metrics", "keywords", "python", "sql"],
        "summary": "Rewrite passive bullets using Google's XYZ formula: Accomplished [X] as measured by [Y], by doing [Z].",
        "action_steps": [
            "Eliminate weak starters like 'Worked on' or 'Responsible for'.",
            "Mirror exact core technical keywords from the target job description naturally in project bullets.",
        ],
    },
    {
        "id": "res_frontend_perf",
        "title": "Modern React + TypeScript State & Streaming UI Patterns",
        "type": "Frontend Engineering",
        "duration_min": 30,
        "skills": ["react", "typescript", "tailwind", "websockets", "accessibility", "vite"],
        "summary": "Build accessible, low-latency interactive dashboards with Web Audio API and clean state management.",
        "action_steps": [
            "Audit keyboard navigation and ARIA status announcements.",
            "Profile render cycles and isolate real-time audio/stream state.",
        ],
    },
    {
        "id": "res_ds_metrics",
        "title": "Applied Statistics, Imbalanced Data & Experimentation",
        "type": "Data Science",
        "duration_min": 35,
        "skills": ["statistics", "a/b testing", "hypothesis testing", "pandas", "scikit-learn", "feature engineering"],
        "summary": "Choose PR-AUC over accuracy, design valid A/B experiments, and prevent data leakage.",
        "action_steps": [
            "Use scikit-learn Pipelines with StratifiedKFold so scalers/vectorizers never leak validation data.",
            "Compute statistical power and minimum detectable effect before launching tests.",
        ],
    },
]

# Curated training corpus for Resume Role Classifier (role_id, resume_text)
RESUME_TRAINING_SAMPLES: list[tuple[str, str]] = [
    ("ml_ai_engineer", "Built end-to-end NLP pipeline using Python, scikit-learn, PyTorch, and Hugging Face Transformers for document classification. Deployed FastAPI inference microservice in Docker with FAISS vector search and RAG prompt engineering."),
    ("ml_ai_engineer", "Machine Learning Engineer Intern. Trained deep learning models in PyTorch, fine-tuned BERT embeddings, built collaborative filtering recommendation system, and improved F1 score by 14% using TF-IDF and SVD features."),
    ("ml_ai_engineer", "Developed generative AI interview assistant combining LLM APIs, LangChain, ChromaDB vector database, speech signal processing with SciPy/NumPy, and automated evaluation harnesses."),
    ("ml_ai_engineer", "AI Research Assistant specializing in natural language processing, sentiment analysis, spaCy named entity recognition, scikit-learn pipelines, and containerized model serving."),
    ("ml_ai_engineer", "Created hybrid recommender and resume parser in Python using cosine similarity, word embeddings, FastAPI, and Docker Compose."),
    ("backend_engineer", "Backend Software Engineer Intern. Designed REST APIs in Python FastAPI and Java Spring Boot backed by PostgreSQL and Redis caching. Containerized microservices with Docker and wrote pytest unit tests."),
    ("backend_engineer", "Built high-throughput order processing service in Go and PostgreSQL. Implemented token-bucket rate limiting in Redis, gRPC internal endpoints, CI/CD pipelines, and comprehensive integration tests."),
    ("backend_engineer", "Software Engineering Intern focused on distributed systems, SQL query optimization, indexing, Django REST framework, asynchronous task queues, and AWS deployment."),
    ("backend_engineer", "Engineered scalable authentication and billing APIs using Node.js, Express, PostgreSQL, WebSockets, Docker, and GitHub Actions."),
    ("backend_engineer", "Backend developer strong in data structures, algorithms, OOP in Java, multithreading, MySQL schema design, and Linux server administration."),
    ("fullstack_developer", "Full-Stack Developer who built a SaaS career platform with React, TypeScript, Tailwind CSS, and FastAPI/PostgreSQL backend. Implemented WebSockets, REST APIs, and responsive dashboards."),
    ("fullstack_developer", "Shipped full-stack e-commerce web app using Next.js, React, Node.js, Express, MongoDB, and Stripe webhooks. Deployed via Docker and automated CI/CD."),
    ("fullstack_developer", "Software Developer Intern experienced across JavaScript, TypeScript, HTML, CSS, React hooks, Python Flask APIs, SQL databases, and Git workflows."),
    ("fullstack_developer", "Built collaborative task tracker with Vite, React, Tailwind CSS, GraphQL, PostgreSQL, and unit testing with Jest and pytest."),
    ("fullstack_developer", "Full-stack engineer bridging clean responsive UI components in React/Redux with scalable RESTful Python backends and Redis caching."),
    ("data_scientist", "Data Scientist Intern. Conducted exploratory data analysis in pandas, NumPy, and SciPy. Designed A/B tests, hypothesis testing frameworks, and churn prediction models in scikit-learn."),
    ("data_scientist", "Built customer segmentation and demand forecasting pipelines using SQL, Python, feature engineering, XGBoost, and interactive Tableau/Power BI dashboards."),
    ("data_scientist", "Quantitative analyst experienced in statistical modeling, regression, classification on imbalanced datasets, PR-AUC evaluation, PySpark ETL, and Matplotlib visualization."),
    ("data_scientist", "Applied statistics and machine learning to optimize pricing experiments, reducing error by 18% through cross-validated feature selection and SQL cohort analysis."),
    ("data_scientist", "Data analytics intern fluent in SQL window functions, pandas data cleaning, A/B experimentation, causal inference basics, and predictive modeling."),
    ("frontend_engineer", "Frontend Engineer passionate about accessible React and TypeScript applications. Built component library with Tailwind CSS, Vite, keyboard navigation, ARIA compliance, and 98 Lighthouse score."),
    ("frontend_engineer", "UI Developer experienced in Next.js, React, Redux Toolkit, modern CSS Grid/Flexbox, Web Audio API visualizations, and GraphQL client caching."),
    ("frontend_engineer", "Crafted responsive analytics dashboards in React, TypeScript, and custom SVG charts with smooth animations, responsive design, and REST API integration."),
    ("frontend_engineer", "Frontend intern focused on semantic HTML, CSS architecture, JavaScript ES6+, React performance profiling, code splitting, and automated UI testing."),
    ("frontend_engineer", "Built interactive web studio in React and TypeScript featuring real-time WebSocket updates, drag-and-drop workflows, and accessible design tokens."),
    ("cloud_devops", "Cloud DevOps Engineer Intern. Automated infrastructure with Terraform on AWS, managed Kubernetes clusters, built GitHub Actions CI/CD pipelines, and configured Prometheus/Grafana monitoring."),
    ("cloud_devops", "Site Reliability Intern skilled in Linux administration, Docker multi-stage builds, Nginx reverse proxies, computer networks, Python automation scripts, and serverless AWS Lambda."),
    ("cloud_devops", "Implemented zero-downtime blue-green Kubernetes deployments, centralized log aggregation, IAM least-privilege policies, and automated container vulnerability scanning."),
    ("cloud_devops", "Platform engineering intern working with GCP, Terraform modules, Helm charts, CI/CD runners, bash/Python tooling, and database backup automation."),
    ("cloud_devops", "DevOps specialist maintaining containerized microservices on AWS ECS/EKS, Docker networking, SSL termination, and observability dashboards."),
]

# Curated training corpus for STAR Component Classifiers & Answer Quality Regressor
# (text, has_situation, has_task, has_action, has_result, quality_score_0_100)
STAR_TRAINING_SAMPLES: list[tuple[str, int, int, int, int, float]] = [
    (
        "During my summer internship at a fintech startup, our checkout API was timing out during peak traffic. "
        "I was tasked with diagnosing the bottleneck and bringing p95 latency under 200ms within one week. "
        "I profiled SQL queries using EXPLAIN ANALYZE, added composite B-tree indexes, and introduced Redis caching for session lookups. "
        "As a result, p95 latency dropped by 68% from 620ms to 195ms and checkout errors fell to zero.",
        1, 1, 1, 1, 95.0,
    ),
    (
        "In our capstone NLP project, our resume classifier struggled with only 61% accuracy on unseen job descriptions. "
        "My responsibility was to redesign the feature pipeline before the final demo. "
        "I engineered a hybrid TF-IDF bigram and SVD embedding pipeline with class-weighted Logistic Regression and cross-validation. "
        "Consequently, macro F1 improved from 0.61 to 0.87 across six engineering roles.",
        1, 1, 1, 1, 92.0,
    ),
    (
        "When our team migrated to FastAPI, two teammates disagreed on synchronous versus async task queues for audio analysis. "
        "I needed to align the team quickly so we would not miss our sprint milestone. "
        "I built a small benchmark comparing response latency under 50 concurrent requests and presented the trade-offs. "
        "We adopted an async worker queue, cutting API timeout failures by 90% and shipping two days ahead of schedule.",
        1, 1, 1, 1, 90.0,
    ),
    (
        "Last semester our hackathon app crashed whenever multiple users uploaded PDFs simultaneously. "
        "I took ownership of stabilizing file ingestion and parsing. "
        "I replaced blocking file reads with streaming async uploads, added size validation, and wrapped pypdf parsing in worker threads. "
        "After the fix, the app handled 100 concurrent uploads smoothly and won second place.",
        1, 1, 1, 1, 88.0,
    ),
    (
        "While building a React dashboard, users reported sluggish typing in the search filter. "
        "I investigated the component tree using React DevTools Profiler, memoized expensive table rows with React.memo, and debounced filter state updates. "
        "Render time dropped from 140ms to 12ms per keystroke.",
        1, 0, 1, 1, 78.0,
    ),
    (
        "My manager asked me to reduce our Docker image size because deployments were taking over 8 minutes. "
        "I switched to a multi-stage Dockerfile with python-slim, pinned dependencies, and added a .dockerignore file. "
        "Image size shrank from 1.8GB to 320MB and CI build time fell by 65%.",
        0, 1, 1, 1, 82.0,
    ),
    (
        "At my university lab, our training dataset had severe class imbalance where positive samples were under 4%. "
        "I implemented StratifiedKFold cross-validation, tuned class weights, and evaluated PR-AUC instead of raw accuracy. "
        "Recall on the minority class doubled from 34% to 71%.",
        1, 0, 1, 1, 80.0,
    ),
    (
        "I worked on a backend project using Python and SQL. I wrote some API endpoints, fixed bugs in the database, and learned about Docker containers. It went pretty well overall.",
        0, 0, 1, 0, 42.0,
    ),
    (
        "Um basically we had a bug in the project and I tried to fix it with my team. We looked at the code and eventually got it working before the deadline.",
        1, 0, 1, 0, 35.0,
    ),
    (
        "During a group assignment, we had a strict three-day deadline to integrate OAuth login. "
        "My goal was to get secure token verification running without blocking frontend development.",
        1, 1, 0, 0, 46.0,
    ),
    (
        "I led the migration of our legacy Flask endpoints to FastAPI with Pydantic schemas, automated pytest coverage, and OpenAPI docs.",
        0, 0, 1, 0, 55.0,
    ),
    (
        "As a result of our optimization, page load speed improved by 45% and user engagement increased significantly.",
        0, 0, 0, 1, 40.0,
    ),
    (
        "In my previous role, customer support tickets spiked after a schema release. "
        "I owned the incident postmortem and recovery plan. "
        "I wrote a rollback migration script, added automated schema compatibility checks in GitHub Actions, and documented runbooks. "
        "Zero migration incidents occurred over the next six months.",
        1, 1, 1, 1, 91.0,
    ),
    (
        "I think maybe I kind of helped with the machine learning model. I just ran scikit-learn on the CSV file and got okay accuracy.",
        0, 0, 1, 0, 28.0,
    ),
    (
        "When building our recommendation engine, cold-start users received irrelevant suggestions. "
        "I was assigned to design an onboarding fallback strategy. "
        "I combined skill-tag TF-IDF vectors with cosine similarity so new users received tailored recommendations immediately upon uploading a resume. "
        "Click-through rate for first-time users rose by 38%.",
        1, 1, 1, 1, 93.0,
    ),
    (
        "To prepare for our product launch, I needed to ensure our REST API could survive traffic spikes. "
        "I ran load tests using Locust, identified connection pool exhaustion in PostgreSQL, tuned pool sizing, and added health checks. "
        "Throughput scaled cleanly to 1,200 requests per second with 99.9% uptime.",
        0, 1, 1, 1, 85.0,
    ),
]
