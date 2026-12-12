from datetime import datetime, timezone
from typing import Optional, List
from sqlmodel import SQLModel, Field, Relationship


class User(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    email: str = Field(unique=True, index=True)
    full_name: str
    hashed_password: Optional[str] = None          # None for Google OAuth-only users
    oauth_provider: str = Field(default="local")   # "local" or "google"
    oauth_sub: Optional[str] = Field(default=None, index=True)  # Unique Google account ID
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    measurements: List["BodyMeasurement"] = Relationship(back_populates="user")
    workouts: List["WorkoutSession"] = Relationship(back_populates="user")
    form_checks: List["FormAnalysis"] = Relationship(back_populates="user")


class BodyMeasurement(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id", index=True)
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # Core biometrics & model prediction
    age: int
    sex: str                                       # "male" or "female"
    weight_kg: float
    height_cm: float
    predicted_calories: Optional[float] = None

    # Major muscle group circumferences (cm)
    neck_cm: Optional[float] = None
    shoulders_cm: Optional[float] = None
    chest_cm: Optional[float] = None
    waist_cm: Optional[float] = None
    hips_cm: Optional[float] = None
    biceps_left_cm: Optional[float] = None
    biceps_right_cm: Optional[float] = None
    forearm_cm: Optional[float] = None
    thigh_left_cm: Optional[float] = None
    thigh_right_cm: Optional[float] = None
    calf_left_cm: Optional[float] = None
    calf_right_cm: Optional[float] = None

    user: Optional[User] = Relationship(back_populates="measurements")


class WorkoutSession(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id", index=True)
    title: str                                     # e.g., "Push Day A"
    performed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    notes: Optional[str] = None

    user: Optional[User] = Relationship(back_populates="workouts")
    sets: List["WorkoutSet"] = Relationship(
        back_populates="session",
        sa_relationship_kwargs={"cascade": "all, delete-orphan"},
    )


class WorkoutSet(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: int = Field(foreign_key="workoutsession.id", index=True)
    exercise_name: str = Field(index=True)         # e.g., "Incline DB Press"
    set_number: int                                # 1, 2, 3...
    weight_kg: float
    reps: int
    rpe: Optional[float] = None

    session: Optional[WorkoutSession] = Relationship(back_populates="sets")


class FormAnalysis(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id", index=True)
    exercise_name: str
    media_path: str
    annotated_path: Optional[str] = None
    user_notes: Optional[str] = None
    status: str = Field(default="completed")
    ai_feedback: Optional[str] = None
    metrics_json: Optional[str] = None  # Structured JSON telemetry for Upgrade 3 LLM coach
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    user: Optional[User] = Relationship(back_populates="form_checks")