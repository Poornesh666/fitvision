import os
from dotenv import load_dotenv
from sqlalchemy import text
from sqlmodel import SQLModel, Session, create_engine

load_dotenv()


def _normalize_database_url(raw_url: str) -> str:
    url = raw_url.strip()
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg://", 1)
    if url.startswith("postgresql://") and "+psycopg" not in url:
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


DATABASE_URL = _normalize_database_url(
    os.getenv("DATABASE_URL", "sqlite:///./fitvision.db")
)

if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
    )
else:
    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,   # Tests stale serverless connections before checkout
        pool_recycle=300,     # Recycles connections every 5 minutes
        pool_size=5,
        max_overflow=5,
    )


def create_db_and_tables() -> None:
    SQLModel.metadata.create_all(engine)
    # Safe additive column migrations for existing SQLite or Postgres tables
    with engine.begin() as conn:
        for col_def in ("annotated_path TEXT", "user_notes TEXT", "metrics_json TEXT"):
            try:
                conn.execute(text(f"ALTER TABLE formanalysis ADD COLUMN {col_def}"))
            except Exception:
                pass  # Column already exists


def get_session():
    """Yields an isolated database session per HTTP request and closes it automatically."""
    with Session(engine) as session:
        yield session