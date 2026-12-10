import os
from authlib.integrations.starlette_client import OAuth, OAuthError
from fastapi import APIRouter, Request, Form, Depends
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, select

from app.database import get_session
from app.models import User
from app.security import hash_password, verify_password

router = APIRouter(prefix="/auth", tags=["Authentication"])
templates = Jinja2Templates(directory="app/templates")

# Configure Authlib with Google's OpenID Connect discovery metadata
oauth = OAuth()
oauth.register(
    name="google",
    client_id=os.getenv("GOOGLE_CLIENT_ID"),
    client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile"},
)


@router.get("")
def auth_page(request: Request, error: str | None = None):
    if request.session.get("user_id"):
        return RedirectResponse(url="/dashboard", status_code=303)
    return templates.TemplateResponse(request, "auth.html", {"error": error})


@router.post("/register")
def register_local(
    request: Request,
    full_name: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    session: Session = Depends(get_session),
):
    normalized_email = email.strip().lower()
    if len(password) < 8:
        return templates.TemplateResponse(
            request,
            "auth.html",
            {"error": "Password must be at least 8 characters."},
            status_code=400,
        )

    existing_user = session.exec(
        select(User).where(User.email == normalized_email)
    ).first()
    if existing_user:
        return templates.TemplateResponse(
            request,
            "auth.html",
            {"error": "An account with this email already exists."},
            status_code=400,
        )

    user = User(
        email=normalized_email,
        full_name=full_name.strip(),
        hashed_password=hash_password(password),
        oauth_provider="local",
    )
    session.add(user)
    session.commit()
    session.refresh(user)

    request.session["user_id"] = user.id
    return RedirectResponse(url="/dashboard", status_code=303)


@router.post("/login")
def login_local(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    session: Session = Depends(get_session),
):
    normalized_email = email.strip().lower()
    user = session.exec(select(User).where(User.email == normalized_email)).first()

    # Return the exact same generic error whether email or password is wrong
    # (also blocks local password login if the user registered via Google only)
    if not user or not user.hashed_password or not verify_password(password, user.hashed_password):
        return templates.TemplateResponse(
            request,
            "auth.html",
            {"error": "Invalid email or password."},
            status_code=401,
        )

    request.session["user_id"] = user.id
    return RedirectResponse(url="/dashboard", status_code=303)


def _build_google_redirect_uri(request: Request) -> str:
    env_uri = (os.getenv("GOOGLE_REDIRECT_URI") or "").strip()
    if env_uri:
        return env_uri
    uri = str(request.url_for("auth_google_callback"))
    if os.getenv("ENV", "development").lower() == "production" and uri.startswith("http://"):
        uri = uri.replace("http://", "https://", 1)
    return uri


@router.get("/google")
async def login_google(request: Request):
    redirect_uri = _build_google_redirect_uri(request)
    return await oauth.google.authorize_redirect(request, redirect_uri)


@router.get("/google/callback", name="auth_google_callback")
async def auth_google_callback(
    request: Request,
    session: Session = Depends(get_session),
):
    try:
        token = await oauth.google.authorize_access_token(request)
    except OAuthError:
        return RedirectResponse(
            url="/auth?error=Google+authentication+failed.+Please+try+again.",
            status_code=303,
        )

    user_info = token.get("userinfo")
    if not user_info or not user_info.get("email"):
        return RedirectResponse(
            url="/auth?error=Could+not+retrieve+email+from+Google.",
            status_code=303,
        )

    google_sub = user_info["sub"]
    email = user_info["email"].strip().lower()
    full_name = user_info.get("name", email.split("@")[0])

    # 1. Check by immutable Google subject ID first, then fall back to email
    user = session.exec(select(User).where(User.oauth_sub == google_sub)).first()
    if not user:
        user = session.exec(select(User).where(User.email == email)).first()

    if user:
        # Account linking: attach Google ID if they originally registered with email/password
        if not user.oauth_sub:
            user.oauth_sub = google_sub
            session.add(user)
            session.commit()
    else:
        user = User(
            email=email,
            full_name=full_name,
            oauth_provider="google",
            oauth_sub=google_sub,
        )
        session.add(user)
        session.commit()
        session.refresh(user)

    request.session["user_id"] = user.id
    return RedirectResponse(url="/dashboard", status_code=303)


@router.post("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/auth", status_code=303)