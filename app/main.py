import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Depends
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, select
from starlette.middleware.sessions import SessionMiddleware

from app.database import create_db_and_tables, get_session
from app.ml.predictor import CaloriePredictor
from app.models import User, BodyMeasurement, WorkoutSession
from app.routers import auth, measurements
from app.security import NotAuthenticatedException, get_current_user
from app.routers import auth, measurements, workouts

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", "ml_artifacts/calorie_model.keras")
SECRET_KEY = os.getenv("SECRET_KEY")

if not SECRET_KEY:
    raise RuntimeError("SECRET_KEY is missing from .env")


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_db_and_tables()
    try:
        app.state.calorie_predictor = CaloriePredictor(MODEL_PATH)
        print(f"Loaded calorie model from {MODEL_PATH}")
    except Exception as exc:
        app.state.calorie_predictor = None
        print(f"Warning: Could not load calorie model ({exc})")
    yield
    app.state.calorie_predictor = None


app = FastAPI(title="FitVision MVP", lifespan=lifespan)
templates = Jinja2Templates(directory="app/templates")

app.add_middleware(
    SessionMiddleware,
    secret_key=SECRET_KEY,
    same_site="lax",
    https_only=False,
)


@app.exception_handler(NotAuthenticatedException)
def unauthenticated_handler(request: Request, exc: NotAuthenticatedException):
    return RedirectResponse(url="/auth", status_code=303)


os.makedirs("app/static/uploads", exist_ok=True)
app.mount("/static", StaticFiles(directory="app/static"), name="static")

app.include_router(auth.router)
app.include_router(measurements.router)
app.include_router(workouts.router)


@app.get("/")
def root():
    return RedirectResponse(url="/dashboard", status_code=303)


@app.get("/dashboard")
def dashboard(
    request: Request,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    latest_measurement = session.exec(
        select(BodyMeasurement)
        .where(BodyMeasurement.user_id == user.id)
        .order_by(BodyMeasurement.recorded_at.desc())
    ).first()

    total_workouts = len(
        session.exec(
            select(WorkoutSession.id).where(WorkoutSession.user_id == user.id)
        ).all()
    )

    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "user": user,
            "latest_measurement": latest_measurement,
            "total_workouts": total_workouts,
        },
    )


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": app.state.calorie_predictor is not None,
    }