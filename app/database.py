import os
from dotenv import load_dotenv
from sqlmodel import SQLModel, Session, create_engine
from sqlalchemy import text

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./fitvision.db")

# SQLite locks connections to a single thread by default; FastAPI uses multiple worker threads
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)


def create_db_and_tables() -> None:
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        for col in ("annotated_path TEXT", "user_notes TEXT"):
            try:
                conn.execute(text(f"ALTER TABLE formanalysis ADD COLUMN {col}"))
            except Exception:
                pass  # Column already exists

def get_session():
    """Yields an isolated database session per HTTP request and closes it automatically."""
    with Session(engine) as session:
        yield session