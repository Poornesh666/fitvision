# FitVision

**Full-Stack AI Workout Logger, Neural Calorie & Weight-Change Simulator, Biomechanical Form Analyzer, and Context-Grounded AI Fitness Coach.**

Live Deployment: **[https://fitvision-ut6c.onrender.com](https://fitvision-ut6c.onrender.com)**

---

## Overview

FitVision combines structured strength-training analytics with lightweight machine learning, computer vision, and generative AI in a single server-rendered web application. Rather than relying on heavy frontend frameworks or raw-video LLM prompts, FitVision uses **HTMX** for partial DOM updates, **pure NumPy** for low-memory neural network inference, **MediaPipe BlazePose + OpenCV** for deterministic joint-angle tracking, and **Gemini 2.5 Flash** grounded in structured biomechanics JSON and live training logs.

---

## System Architecture

```text
[Browser: Tailwind CSS + HTMX + Chart.js]
        │
        ▼  (Signed HttpOnly, SameSite=Lax Session Cookie)
[FastAPI Application Layer (Uvicorn / Docker)]
   ├── Auth & Security     ──► Authlib (Google OAuth2 / OIDC) + bcrypt
   ├── Workouts & Body     ──► [Supabase PostgreSQL] (Users, Sets, Measurements, CV Telemetry)
   ├── CaloriePredictor    ──► Pure NumPy (.npz) Vectorized (N, 7) Batch Forward Pass
   ├── Form Check Pipeline ──► Background Worker (OpenCV + MediaPipe BlazePose FSM)
   │                                └──► Live Job Progress ──► [Upstash Redis] (SETEX TTL)
   └── AI Fitness Coach    ──► [Gemini 2.5 Flash] ◄── Context Assembler (Postgres + Redis Memory)
```

---

## Key Features

- **Dual Authentication & Data Isolation:** Supports Google OAuth2 (`sub`-based account linking) and local email/password sign-in (`bcrypt`), with strict `user_id` scoping across every database query.
- **Hevy-Style Workout Logger:** Dynamic exercise blocks and set rows powered by server-generated UUIDs and HTMX partials, saved atomically in PostgreSQL transactions.
- **Body Tracking & Neural Calorie Simulator:** Tracks body weight and 12 muscle-group circumferences alongside Mifflin-St Jeor BMR/TDEE calculations and a 7-feature neural network that simulates weight-change outcomes across 10 calorie intake levels in a single batch pass.
- **Asynchronous Computer Vision Form Check:** Analyzes uploaded workout photos and videos (`Barbell Back Squat`, `Conventional Deadlift`, `Barbell Bench Press`, `Overhead Press`, `Push-Up`), streaming live frame-by-frame progress via Upstash Redis and rendering annotated skeleton overlays with joint-angle HUDs.
- **Context-Grounded 2-Way AI Coach:** Answers both general training/nutrition questions and personalized form audits by injecting the athlete's latest body metrics, recent logged sets, structured CV telemetry JSON (`reps`, `min_primary_angle`, `max_primary_angle`, `in_range_pct`), and multi-turn Redis conversation history.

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