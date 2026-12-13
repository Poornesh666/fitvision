# FitVision

**Full-Stack AI Workout Logger, Neural Calorie & Weight-Change Simulator, Biomechanical Form Analyzer, and Context-Grounded AI Fitness Coach.**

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
        NP["CaloriePredictor (Pure NumPy .npz Vectorized Batch)"]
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
    CORE -->|"N x 7 Float32 Matrix"| NP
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

1. **Authentication & Tenant Isolation:** Users sign in via Google OpenID Connect (`Authlib`) or local `bcrypt` credentials. FastAPI issues a signed `HttpOnly`, `SameSite=Lax` session cookie, and every database query enforces `user_id` ownership filtering.
2. **Synchronous CRUD & Vectorized ML Inference:** Workout sessions, sets, and body measurements persist in **Supabase PostgreSQL** (`pool_pre_ping=True`, `pool_recycle=300`). Calorie simulations pack 10 candidate intakes into a single `(10, 7)` `float32` matrix evaluated by the preloaded pure-**NumPy** neural network (`ml_artifacts/calorie_weights.npz`) and return an HTMX HTML partial.
3. **Asynchronous Computer Vision Pipeline (Request–Acknowledge–Poll):** Uploading a lift video saves the raw file, inserts a `processing` record in PostgreSQL, queues a FastAPI background worker, and returns a `303` redirect in `< 200 ms`. The worker downscales frames (`640px` max edge, `~12 FPS` stride), tracks joint angles via **MediaPipe BlazePose** and a `50°` hysteresis FSM, streams progress to **Upstash Redis** (`SETEX`), and writes the annotated `.webm` overlay plus structured `metrics_json` back to PostgreSQL while HTMX polls `/form-check/{id}/card` every `1s`.
4. **Context-Grounded 2-Way AI Coach:** Each message sent to `/coach/message` triggers `CoachService` to assemble the athlete's latest body metrics, recent logged sets, and compact `~150-token` CV telemetry JSON from PostgreSQL alongside the last 12 conversation turns from Redis (`RPUSH` + `LTRIM` + `EXPIRE`), grounding **Gemini 2.5 Flash** (`google-genai`) without raw-video token overhead.

---

## Production Engineering & Optimizations

| Challenge | Engineering Solution | Impact |
| :--- | :--- | :--- |
| **512 MB Container Memory Ceiling** | Exported Keras 3 `Normalization` statistics and `Dense` weights to `.npz` + `.json` and implemented a pure NumPy forward pass (`app/ml/predictor.py`). | Reduced baseline RAM from `~420 MB` to `~115 MB` with zero training-serving skew. |
| **HTTP Timeouts on Video Uploads** | Split inference into Request–Acknowledge–Poll: `POST` queues FastAPI `BackgroundTasks` and returns `303` in `sub-200 ms` while HTMX polls `/card` every `1s`. | Prevented reverse-proxy `504` timeouts and added live percentage feedback. |
| **CPU Video Encoding Latency** | Downscaled frames to a `640px` longest edge (`cv2.INTER_AREA`) and sampled at `~12 FPS` temporal stride before BlazePose inference. | Sped up video processing `~3x–5x` while preserving joint-angle accuracy. |
| **False Reps During Pauses/Jitter** | Built a two-state Finite State Machine (`TOP` $\rightarrow$ `BOTTOM` `< 105°`, `BOTTOM` $\rightarrow$ `TOP` `> 155°`) with dominant-side visibility selection. | Created a `50°` hysteresis deadband that avoids pause double-counts. |
| **Database Lock Contention** | Separated durable storage (Supabase PostgreSQL with `pool_pre_ping`) from high-frequency ephemeral state (Upstash Redis `SETEX` & `RPUSH`/`LTRIM`). | Eliminated DB write churn during live progress polling and bounded chat history to 12 turns. |
| **LLM Video Latency & Hallucinations** | Passed deterministic CV telemetry JSON (`~150 tokens`) instead of raw 30 FPS video frames into Gemini 2.5 Flash. | Delivered grounded biomechanical feedback in `~1–2s` at minimal token cost. |

---

## Tech Stack

- **Backend:** Python 3.11, FastAPI, Uvicorn, SQLModel (SQLAlchemy), Psycopg 3
- **Databases & Caching:** PostgreSQL (Supabase), Redis (Upstash)
- **Frontend:** Jinja2 Templates, Tailwind CSS, HTMX, Chart.js
- **ML & Computer Vision:** NumPy, MediaPipe BlazePose, OpenCV (`opencv-python-headless`)
- **Generative AI:** Google Gen AI SDK (`google-genai`, `gemini-2.5-flash`)
- **Auth & Deployment:** Authlib, `bcrypt`, Starlette Sessions, Docker, Render

---

## Project Structure

```text
fitvision/
├── Dockerfile                      # Production container configuration
├── requirements.txt                # Slim runtime dependencies (pure NumPy, no TensorFlow)
├── ml_artifacts/
│   ├── calorie_arch.json           # Exported neural network layer topology
│   └── calorie_weights.npz         # Exported normalization stats & dense weights
└── app/
    ├── main.py                     # FastAPI app, lifespan model loader, middleware & /health
    ├── database.py                 # PostgreSQL/SQLite engine, connection pooling & session DI
    ├── models.py                   # SQLModel schemas (User, BodyMeasurement, Workout, FormAnalysis)
    ├── security.py                 # bcrypt hashing & signed session authentication guards
    ├── cv_engine/
    │   └── analyzer.py             # MediaPipe pose tracking, vector angles, FSM & video overlay
    ├── ml/
    │   └── predictor.py            # Pure NumPy neural forward pass & BMR/TDEE simulator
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

## License

MIT License