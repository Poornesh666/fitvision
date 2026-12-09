import bcrypt
from fastapi import Request, Depends
from sqlmodel import Session
from app.database import get_session
from app.models import User


class NotAuthenticatedException(Exception):
    """Raised when an unauthenticated browser requests a protected HTML page."""
    pass


def hash_password(plain_password: str) -> str:
    """Hashes a plaintext password using bcrypt with a unique per-user salt."""
    password_bytes = plain_password.encode("utf-8")
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password_bytes, salt).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verifies a plaintext password against a stored bcrypt hash in constant time."""
    return bcrypt.checkpw(
        plain_password.encode("utf-8"),
        hashed_password.encode("utf-8"),
    )


def get_current_user(
    request: Request,
    session: Session = Depends(get_session),
) -> User:
    """Reads user_id from the signed session cookie and fetches the active User."""
    user_id = request.session.get("user_id")
    if not user_id:
        raise NotAuthenticatedException()

    user = session.get(User, user_id)
    if not user:
        request.session.clear()
        raise NotAuthenticatedException()

    return user