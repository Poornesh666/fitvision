import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Depends
from fastapi.responses import RedirectResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from app.database import create_db_and_tables
from app.ml.predictor import CaloriePredictor
from app.models import User
from app.routers import auth
from app.security import NotAuthenticatedException, get_current_user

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


@app.get("/")
def root():
    return RedirectResponse(url="/dashboard", status_code=303)


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request, user: User = Depends(get_current_user)):
    # Temporary placeholder until we wire up live stats in Milestone 4
    html = f"""
    <div class='bg-slate-900 border border-slate-800 rounded-xl p-6'>
        <h1 class='text-2xl font-bold text-emerald-400'>Welcome, {user.full_name}</h1>
        <p class='text-slate-400 mt-1'>Signed in via <span class='text-slate-200 font-medium'>{user.oauth_provider}</span> ({user.email})</p>
    </div>
    """
    return templates.TemplateResponse(
        request,
        "base.html",
        {"user": user},
    ) if False else HTMLResponse(
        f"""<!DOCTYPE html><html><head><script src='https://cdn.tailwindcss.com'></script></head>
        <body class='bg-slate-950 text-slate-100 p-8'>
            {html}
            <form action='/auth/logout' method='post' class='mt-4'>
                <button class='px-4 py-2 bg-slate-800 rounded-lg text-sm hover:bg-slate-700'>Logout</button>
            </form>
        </body></html>"""
    )


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": app.state.calorie_predictor is not None,
    }