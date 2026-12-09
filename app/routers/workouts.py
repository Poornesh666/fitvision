from itertools import groupby
from uuid import uuid4
from fastapi import APIRouter, Request, Depends, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, select
from starlette.datastructures import FormData

from app.database import get_session
from app.models import User, WorkoutSession, WorkoutSet
from app.security import get_current_user

router = APIRouter(prefix="/workouts", tags=["Workouts"])
templates = Jinja2Templates(directory="app/templates")

COMMON_EXERCISES = [
    "Incline DB Press",
    "Barbell Bench Press",
    "Barbell Back Squat",
    "Conventional Deadlift",
    "Overhead Press",
    "Lat Pulldown",
    "Seated Cable Row",
    "Romanian Deadlift",
    "DB Lateral Raise",
    "Barbell Curl",
    "Tricep Rope Pushdown",
]


def _get_owned_workout(
    workout_id: int,
    user_id: int,
    session: Session,
) -> WorkoutSession:
    """Fetches a workout ONLY if it belongs to the authenticated user (prevents IDOR)."""
    workout = session.exec(
        select(WorkoutSession).where(
            WorkoutSession.id == workout_id,
            WorkoutSession.user_id == user_id,
        )
    ).first()
    if not workout:
        raise HTTPException(status_code=404, detail="Workout not found.")
    return workout


def _attach_sets_from_form(
    form: FormData,
    workout_id: int,
    session: Session,
) -> int:
    """Parses dynamic exercise blocks & set rows from form data and queues WorkoutSets."""
    block_ids = form.getlist("block_ids")
    total_sets_added = 0

    for bid in block_ids:
        exercise_name = str(form.get(f"exercise_{bid}") or "").strip()
        if not exercise_name:
            continue

        weights = form.getlist(f"weight_{bid}")
        reps_list = form.getlist(f"reps_{bid}")
        rpes = form.getlist(f"rpe_{bid}")

        for idx, (w_raw, r_raw, rpe_raw) in enumerate(zip(weights, reps_list, rpes), start=1):
            if not str(w_raw).strip() or not str(r_raw).strip():
                continue

            rpe_val = float(rpe_raw) if str(rpe_raw).strip() else None
            workout_set = WorkoutSet(
                session_id=workout_id,
                exercise_name=exercise_name,
                set_number=idx,
                weight_kg=float(w_raw),
                reps=int(r_raw),
                rpe=rpe_val,
            )
            session.add(workout_set)
            total_sets_added += 1

    return total_sets_added


@router.get("")
def workouts_page(
    request: Request,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    past_sessions = session.exec(
        select(WorkoutSession)
        .where(WorkoutSession.user_id == user.id)
        .order_by(WorkoutSession.performed_at.desc())
    ).all()

    return templates.TemplateResponse(
        request,
        "workouts.html",
        {
            "user": user,
            "past_sessions": past_sessions,
            "initial_block_id": uuid4().hex[:8],
            "common_exercises": COMMON_EXERCISES,
        },
    )


@router.get("/partials/exercise-block")
def add_exercise_block_partial(
    request: Request,
    user: User = Depends(get_current_user),
):
    return templates.TemplateResponse(
        request,
        "_exercise_block.html",
        {
            "block_id": uuid4().hex[:8],
            "common_exercises": COMMON_EXERCISES,
            "exercise_name": None,
            "existing_sets": None,
        },
    )


@router.get("/partials/set-row")
def add_set_row_partial(
    request: Request,
    block_id: str,
    user: User = Depends(get_current_user),
):
    return templates.TemplateResponse(
        request,
        "_set_row.html",
        {"block_id": block_id, "set_item": None},
    )


@router.post("")
async def save_workout_session(
    request: Request,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    form = await request.form()
    title = str(form.get("title") or "Workout Session").strip()
    notes = str(form.get("notes") or "").strip() or None

    workout = WorkoutSession(
        user_id=user.id,
        title=title,
        notes=notes,
    )
    session.add(workout)
    session.flush()

    if _attach_sets_from_form(form, workout.id, session) == 0:
        session.rollback()
        return RedirectResponse(url="/workouts", status_code=303)

    session.commit()
    return RedirectResponse(url="/workouts", status_code=303)


@router.get("/{workout_id}/edit")
def edit_workout_page(
    request: Request,
    workout_id: int,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    workout = _get_owned_workout(workout_id, user.id, session)

    # Sort sets by primary key so exercises and set numbers stay in original entry order
    ordered_sets = sorted(workout.sets, key=lambda s: (s.id or 0))
    exercise_groups = [
        {
            "block_id": uuid4().hex[:8],
            "exercise_name": ex_name,
            "sets": list(group),
        }
        for ex_name, group in groupby(ordered_sets, key=lambda s: s.exercise_name)
    ]

    return templates.TemplateResponse(
        request,
        "edit_workout.html",
        {
            "user": user,
            "workout": workout,
            "exercise_groups": exercise_groups,
            "common_exercises": COMMON_EXERCISES,
        },
    )


@router.post("/{workout_id}/edit")
async def update_workout_session(
    request: Request,
    workout_id: int,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    workout = _get_owned_workout(workout_id, user.id, session)
    form = await request.form()

    workout.title = str(form.get("title") or "Workout Session").strip()
    workout.notes = str(form.get("notes") or "").strip() or None
    session.add(workout)

    # Replace child sets atomically inside one transaction
    for old_set in list(workout.sets):
        session.delete(old_set)
    session.flush()

    if _attach_sets_from_form(form, workout.id, session) == 0:
        session.rollback()
        return RedirectResponse(url=f"/workouts/{workout_id}/edit", status_code=303)

    session.commit()
    return RedirectResponse(url="/workouts", status_code=303)


@router.post("/{workout_id}/delete")
def delete_workout_session(
    workout_id: int,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    workout = _get_owned_workout(workout_id, user.id, session)
    # Cascade delete on WorkoutSession.sets automatically deletes all child WorkoutSet rows
    session.delete(workout)
    session.commit()
    return RedirectResponse(url="/workouts", status_code=303)