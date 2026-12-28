# FitVision

**Full-Stack AI Workout Logger, Neural Exercise Calorie Estimator, Biomechanical Form Analyzer, and Context-Grounded AI Fitness Coach.**

Live Deployment: **[https://fitvision-ut6c.onrender.com](https://fitvision-ut6c.onrender.com)**

---

## Overview

FitVision combines structured strength-training analytics with lightweight machine learning, computer vision, and generative AI in a single server-rendered web application. Rather than relying on heavy frontend frameworks or raw-video LLM prompts, FitVision uses **HTMX** for partial DOM updates, **pure NumPy** for low-memory neural network inference, **MediaPipe BlazePose + OpenCV** for deterministic joint-angle tracking, and **Gemini 2.5 Flash** grounded in structured biomechanics JSON and live training logs.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Client["Client Layer (Browser)"]
        UI["Jinja2 + Tailwind CSS + Chart.js"]
        HTMX["HTMX (Partial DOM Swaps & 1s Polling)"]
        UI <--> HTMX
    end

    subgraph API["Application Layer (FastAPI / Uvicorn in Docker)"]
        MW["Starlette SessionMiddleware (Signed HttpOnly Cookie)"]
        AUTH["Auth Router (Google OAuth2 / OIDC + bcrypt)"]
        CORE["Workouts & Measurements Routers"]
        FCR["Form Check Router (Async Upload & Card Partial)"]
        COACHR["AI Coach Router (2-Way HTMX Chat)"]
        MW --> AUTH & CORE & FCR & COACHR
    end

    subgraph Compute["ML, Computer Vision & GenAI Engines"]
        NP["CaloriePredictor (NumPy weights + scaler)"]
        CV["CV Worker (OpenCV 640px/12fps + MediaPipe BlazePose FSM)"]
        LLM["CoachService (Context Assembler + Gemini 2.5 Flash)"]
    end

    subgraph Storage["Polyglot Persistence & Storage"]
        PG[("Supabase PostgreSQL\n(Users, Workouts, Metrics, CV JSON)")]
        RD[("Upstash Redis (TLS)\n(cv:progress TTL & 12-Turn Chat)")]
        FS["Static Media Store\n(Raw & Annotated .webm)"]
    end

    HTMX <-->|"HTTP / HTML Fragments"| MW
    AUTH <-->|"OAuth2 / User Lookup"| PG
    CORE <-->|"SQLModel CRUD"| PG
    CORE -->|"Seven exercise features"| NP
    FCR -->|"Queue BackgroundTasks"| CV
    FCR <-->|"Poll Progress (1s)"| RD
    CV -->|"SETEX Progress"| RD
    CV -->|"Save .webm Overlay"| FS
    CV -->|"Persist metrics_json"| PG
    COACHR -->|"User Prompt"| LLM
    LLM <-->|"Read Logs & CV JSON"| PG
    LLM <-->|"RPUSH / LTRIM History"| RD
```

### Core Request & Data Flows

1. **Authentication & Tenant Isolation:** Users sign in via Google OpenID Connect (`Authlib`) or local `bcrypt` credentials. FastAPI issues a signed `HttpOnly`, `SameSite=Lax` session cookie, and user-owned records are filtered by `user_id`.
2. **Synchronous CRUD & ML Inference:** Workout sessions, sets and body measurements persist in PostgreSQL. The calorie estimator standardizes seven exercise features and runs a preloaded PyTorch-trained ANN using NumPy. A separate formula-based calculator estimates BMR, TDEE, daily calorie targets and protein requirements.
3. **Asynchronous Computer Vision Pipeline (Request–Acknowledge–Poll):** Uploading a lift video saves the raw file, inserts a `processing` record in PostgreSQL, queues a FastAPI background worker, and returns a `303` redirect without waiting for video analysis. The worker downscales frames (`640px` max edge, `~12 FPS` stride), tracks joint angles via **MediaPipe BlazePose** and a `50°` hysteresis FSM, streams progress to **Upstash Redis** (`SETEX`), and writes the annotated `.webm` overlay plus structured `metrics_json` back to PostgreSQL while HTMX polls `/form-check/{id}/card` every `1s`.
4. **Context-Grounded 2-Way AI Coach:** Each message sent to `/coach/message` triggers `CoachService` to assemble the athlete's latest body metrics, recent logged sets, and compact structured CV telemetry JSON from PostgreSQL alongside the last 12 conversation turns from Redis (`RPUSH` + `LTRIM` + `EXPIRE`), grounding **Gemini 2.5 Flash** (`google-genai`) without raw-video token overhead.

---

## Production Engineering & Optimizations

| Challenge | Engineering Solution | Benefit |
| :--- | :--- | :--- |
| ML runtime overhead | Export PyTorch weights, biases and scaler parameters to `.npz`; implement the forward pass in NumPy. | Avoids the PyTorch runtime during serving; numerical equivalence verified in the notebook. |
| Repeated model loading | Load and validate model artifacts in the FastAPI lifespan handler. | Reuses the predictor across requests within each worker. |
| Long-running video requests | Use FastAPI `BackgroundTasks`, a 303 redirect and HTMX polling. | Returns control to the browser before analysis completes. |
| CPU video processing | Resize frames and sample at approximately 12 FPS before pose inference. | Reduces the number and size of processed frames. |
| False repetition counts | Use a two-state finite state machine with hysteresis and dominant-side visibility selection. | Reduces duplicate counts caused by pauses and landmark jitter. |
| Temporary state updates | Store job progress and bounded chat history in Redis with expiration. | Separates ephemeral state from durable relational records. |
| LLM context overhead | Provide structured biomechanics metrics and recent training logs to Gemini instead of raw video. | Supplies relevant context without transmitting video frames to the LLM. |

## Machine Learning: Exercise Calorie Prediction

Training and experiments are documented in [`FitVision_PyTorch.ipynb`](FitVision_PyTorch.ipynb).

- **Dataset:** [Calories Burnt Prediction](https://www.kaggle.com/datasets/ruchikakumbhar/calories-burnt-prediction), 15,000 records.
- **Features:** Gender, age, height, weight, exercise duration, heart rate and body temperature.
- **Split:** 70% training (10,500), 15% validation (2,250), 15% test (2,250).
- **Preprocessing:** Gender encoding and StandardScaler fitted on training data only.
- **Architecture:** Fully connected regression ANN, `7 → 128 → 64 → 1`, with ReLU hidden activations and a linear output.
- **Training:** MSE loss; optimizer and regularization experiments; selected L2-regularized model.

### Recorded evaluation results

| Metric | Final test set |
| --- | ---: |
| MAE (kcal) | 0.340591 |
| MSE (kcal²) | 0.220406 |
| RMSE (kcal) | 0.469474 |
| R² | 0.999945 |

These are recorded notebook results on the dataset split, not evidence of clinical or real-world accuracy. The notebook reports one duplicate feature row; future evaluation should remove duplicates before splitting and validate on independent data.

### Lightweight NumPy inference

```mermaid
flowchart LR
    A[PyTorch training] --> B[Export weights and biases]
    A --> C[Export scaler mean and scale]
    B --> D[NumPy predictor]
    C --> D
    E[Seven raw features] --> D
    D --> F[Standardize inputs]
    F --> G[Dense + ReLU]
    G --> H[Dense + ReLU]
    H --> I[Linear output]
    I --> J[Estimated exercise calories]
```

The predictor implements `X @ W.T + b` and ReLU directly in NumPy. It validates artifact shapes and finite values, applies the exported scaler, and clamps negative calorie predictions to zero. No PyTorch runtime is required by the predictor.

| PyTorch vs. NumPy (recorded notebook comparison) | Result |
| --- | ---: |
| Maximum absolute difference | 3.0517578e-05 |
| Mean absolute difference | 3.905402e-06 |
| `np.allclose(atol=1e-4, rtol=1e-5)` | True |

The comparison uses standardized test inputs. Current end-to-end memory and latency savings have not been re-benchmarked.

### Nutrition estimation

Daily nutrition targets are calculated separately using the Mifflin–St Jeor BMR equation, activity multipliers, goal-specific calorie adjustments and body-weight-based protein targets. These calculations do not use the ANN.

---

## Tech Stack

- **Backend:** Python 3.11, FastAPI, Uvicorn, SQLModel (SQLAlchemy), Psycopg 3
- **Databases & Caching:** PostgreSQL (Supabase), Redis (Upstash)
- **Frontend:** Jinja2 Templates, Tailwind CSS, HTMX, Chart.js
- **ML Training:** PyTorch, scikit-learn, pandas
- **ML Inference & Computer Vision:** NumPy, MediaPipe BlazePose, OpenCV (`opencv-python-headless`)
- **Generative AI:** Google Gen AI SDK (`google-genai`, `gemini-2.5-flash`)
- **Auth & Deployment:** Authlib, `bcrypt`, Starlette Sessions, Docker, Render

---

## Project Structure

```text
fitvision/
├── Dockerfile                      # Production container configuration
├── requirements.txt                # Runtime dependencies (required; not in supplied archive)
├── FitVision_PyTorch.ipynb          # Training, experiments and evaluation
├── ml_artifacts/
│   └── calorie_burn/
│       ├── calorie_weights.npz     # PyTorch dense weights and biases
│       └── scaler.npz              # Training feature mean and scale
└── app/
    ├── main.py                     # FastAPI app, lifespan model loader, middleware & /health
    ├── database.py                 # PostgreSQL/SQLite engine, connection pooling & session DI
    ├── models.py                   # SQLModel schemas (User, BodyMeasurement, Workout, FormAnalysis)
    ├── security.py                 # bcrypt hashing & signed session authentication guards
    ├── cv_engine/
    │   └── analyzer.py             # MediaPipe pose tracking, vector angles, FSM & video overlay
    ├── ml/
    │   └── predictor.py            # NumPy ANN inference & formula-based nutrition estimates
    ├── services/
    │   ├── redis_store.py          # Upstash Redis progress tracking, chat window & RAM fallback
    │   └── coach_service.py        # PostgreSQL + CV JSON context assembler & Gemini 2.5 client
    ├── routers/
    │   ├── auth.py                 # Local auth & Google OAuth2 callback routes
    │   ├── measurements.py         # Biometrics CRUD & HTMX neural calorie estimator
    │   ├── workouts.py             # Dynamic exercise/set workout logger
    │   ├── form_check.py           # Async upload, background CV job & HTMX card polling
    │   └── coach.py                # 2-way AI Fitness Coach routes
    ├── templates/                  # Jinja2 pages and HTMX HTML fragments
    └── static/
        ├── favicon.svg             # Monochrome vector favicon
        └── uploads/                # Temporary raw and annotated media storage
```

---

## Local Setup

1. **Clone the repository and create a virtual environment:**
   ```bash
   git clone https://github.com/Poornesh666/fitvision.git
   cd fitvision
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   Ensure `requirements.txt` is present in your checkout. It is required by the Dockerfile but was absent from the supplied source archive.
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Create a `.env` file in the root directory:
   ```env
   SECRET_KEY=replace-with-a-long-random-secret
   GOOGLE_CLIENT_ID=your-google-oauth-client-id
   GOOGLE_CLIENT_SECRET=your-google-oauth-client-secret
   GOOGLE_REDIRECT_URI=http://localhost:8000/auth/google/callback

   # Optional: defaults to local SQLite and in-memory fallback if omitted
   DATABASE_URL=sqlite:///./fitvision.db
   REDIS_URL=rediss://default:your-password@your-host.upstash.io:6379

   # Required for the /coach AI assistant
   GEMINI_API_KEY=your-google-ai-studio-api-key
   GEMINI_MODEL=gemini-2.5-flash
   ```

4. **Run the development server:**
   ```bash
   uvicorn app.main:app --reload
   ```
   Open `http://localhost:8000` (or check `http://localhost:8000/health` to verify subsystem status).

---

## Limitations & Future Improvements

- Calorie and nutrition estimates are informational, not medical advice.
- Pose analysis depends on camera angle, visibility and video quality.
- FastAPI background tasks are in-process, not a durable distributed job queue; a worker restart can interrupt analysis.
- Local uploaded media and in-memory Redis fallback are not shared across replicas. Object storage and a dedicated task queue would support horizontal scaling.
- AI coaching can produce inaccurate recommendations despite contextual grounding.
- Re-benchmark production RAM, request latency and video throughput on the current implementation.

## License

MIT (as stated in the original README; confirm the repository includes the license file).
