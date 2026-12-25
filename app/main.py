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
from app.models import User, BodyMeasurement, WorkoutSession, FormAnalysis
from app.routers import auth, measurements, workouts, form_check
from app.security import NotAuthenticatedException, get_current_user
from app.database import create_db_and_tables, engine, get_session
from app.services.redis_store import redis_health_status
from app.routers import auth, measurements, workouts, form_check, coach

load_dotenv()

MODEL_PATH = os.getenv("CALORIE_BURN_ARTIFACTS_DIR", "ml_artifacts/calorie_burn")
SECRET_KEY = os.getenv("SECRET_KEY")
IS_PRODUCTION = os.getenv("ENV", "development").lower() == "production"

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


app = FastAPI(title="FitVision", lifespan=lifespan)
templates = Jinja2Templates(directory="app/templates")

app.add_middleware(
    SessionMiddleware,
    secret_key=SECRET_KEY,
    same_site="lax",
    https_only=IS_PRODUCTION,
)


@app.exception_handler(NotAuthenticatedException)
def unauthenticated_handler(request: Request, exc: NotAuthenticatedException):
    return RedirectResponse(url="/auth", status_code=303)


os.makedirs("app/static/uploads", exist_ok=True)
app.mount("/static", StaticFiles(directory="app/static"), name="static")

app.include_router(auth.router)
app.include_router(measurements.router)
app.include_router(workouts.router)
app.include_router(form_check.router)
app.include_router(coach.router)


@app.get("/")
def root():
    return RedirectResponse(url="/dashboard", status_code=303)


@app.get("/dashboard")
def dashboard(
    request: Request,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    measurements_asc = session.exec(
        select(BodyMeasurement)
        .where(BodyMeasurement.user_id == user.id)
        .order_by(BodyMeasurement.recorded_at.asc())
    ).all()

    latest_measurement = measurements_asc[-1] if measurements_asc else None
    weight_labels = [m.recorded_at.strftime("%b %d") for m in measurements_asc[-12:]]
    weight_values = [m.weight_kg for m in measurements_asc[-12:]]

    user_workouts = session.exec(
        select(WorkoutSession).where(WorkoutSession.user_id == user.id)
    ).all()
    total_workouts = len(user_workouts)
    total_volume_kg = round(
        sum(s.weight_kg * s.reps for w in user_workouts for s in w.sets)
    )

    total_form_checks = len(
        session.exec(
            select(FormAnalysis.id).where(FormAnalysis.user_id == user.id)
        ).all()
    )

    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "user": user,
            "latest_measurement": latest_measurement,
            "weight_labels": weight_labels,
            "weight_values": weight_values,
            "total_workouts": total_workouts,
            "total_volume_kg": total_volume_kg,
            "total_form_checks": total_form_checks,
        },
    )


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": app.state.calorie_predictor is not None,
        "db_dialect": engine.dialect.name,
        "redis": redis_health_status(),
        "ai_coach_configured": bool((os.getenv("GEMINI_API_KEY") or "").strip()),
    }