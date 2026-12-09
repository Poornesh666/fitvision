import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from app.database import create_db_and_tables
from app.ml.predictor import CaloriePredictor

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", "ml_artifacts/calorie_model.keras")
SECRET_KEY = os.getenv("SECRET_KEY")

if not SECRET_KEY:
    raise RuntimeError("SECRET_KEY is missing from .env")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Create SQLite tables if they do not exist yet
    create_db_and_tables()

    # 2. Load the Keras neural network once at startup and attach to app.state
    try:
        app.state.calorie_predictor = CaloriePredictor(MODEL_PATH)
        print(f"Loaded calorie model from {MODEL_PATH}")
    except Exception as exc:
        app.state.calorie_predictor = None
        print(f"Warning: Could not load calorie model ({exc})")

    yield

    # Shutdown cleanup
    app.state.calorie_predictor = None


app = FastAPI(title="FitVision MVP", lifespan=lifespan)

# Signed cookie sessions (required for Authlib Google OAuth2 state & login persistence)
# Note: Set https_only=True when deploying behind HTTPS in production
app.add_middleware(
    SessionMiddleware,
    secret_key=SECRET_KEY,
    same_site="lax",
    https_only=False,
)

os.makedirs("app/static/uploads", exist_ok=True)
app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": app.state.calorie_predictor is not None,
    }