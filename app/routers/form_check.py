import os
import shutil
from uuid import uuid4
from fastapi import APIRouter, Request, Form, UploadFile, File, Depends, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, select

from app.cv_engine.analyzer import analyze_workout_media
from app.database import get_session
from app.models import User, FormAnalysis
from app.security import get_current_user

router = APIRouter(prefix="/form-check", tags=["Form Check"])
templates = Jinja2Templates(directory="app/templates")

UPLOAD_DIR = "app/static/uploads"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov", ".avi", ".webm"}
SUPPORTED_EXERCISES = [
    "Barbell Back Squat",
    "Conventional Deadlift",
    "Barbell Bench Press",
    "Overhead Press",
    "Push-Up",
]


def _get_owned_analysis(analysis_id: int, user_id: int, session: Session) -> FormAnalysis:
    record = session.exec(
        select(FormAnalysis).where(
            FormAnalysis.id == analysis_id,
            FormAnalysis.user_id == user_id,
        )
    ).first()
    if not record:
        raise HTTPException(status_code=404, detail="Form analysis not found.")
    return record


def _safe_delete_static_file(rel_path: str | None) -> None:
    if not rel_path:
        return
    abs_path = os.path.join("app/static", rel_path)
    if os.path.isfile(abs_path):
        os.remove(abs_path)


@router.get("")
def form_check_page(
    request: Request,
    error: str | None = None,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    analyses = session.exec(
        select(FormAnalysis)
        .where(FormAnalysis.user_id == user.id)
        .order_by(FormAnalysis.created_at.desc())
    ).all()

    return templates.TemplateResponse(
        request,
        "form_check.html",
        {
            "user": user,
            "analyses": analyses,
            "exercises": SUPPORTED_EXERCISES,
            "error": error,
        },
    )


@router.post("")
def upload_and_analyze(
    exercise_name: str = Form(...),
    user_notes: str | None = Form(None),
    media_file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    ext = os.path.splitext(media_file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return RedirectResponse(
            url="/form-check?error=Unsupported+file+type.+Upload+MP4,+MOV,+JPG,+or+PNG.",
            status_code=303,
        )

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    raw_filename = f"raw_{uuid4().hex[:12]}{ext}"
    raw_abs_path = os.path.join(UPLOAD_DIR, raw_filename)

    with open(raw_abs_path, "wb") as buffer:
        shutil.copyfileobj(media_file.file, buffer)

    annotated_rel, feedback = analyze_workout_media(raw_abs_path, exercise_name, UPLOAD_DIR)

    record = FormAnalysis(
        user_id=user.id,
        exercise_name=exercise_name,
        media_path=f"uploads/{raw_filename}",
        annotated_path=annotated_rel,
        user_notes=user_notes.strip() if user_notes and user_notes.strip() else None,
        status="completed" if annotated_rel else "warning",
        ai_feedback=feedback,
    )
    session.add(record)
    session.commit()
    return RedirectResponse(url="/form-check", status_code=303)


@router.get("/{analysis_id}/edit")
def edit_form_check_page(
    request: Request,
    analysis_id: int,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    record = _get_owned_analysis(analysis_id, user.id, session)
    return templates.TemplateResponse(
        request,
        "edit_form_check.html",
        {"user": user, "record": record, "exercises": SUPPORTED_EXERCISES},
    )


@router.post("/{analysis_id}/edit")
def update_form_check(
    analysis_id: int,
    exercise_name: str = Form(...),
    user_notes: str | None = Form(None),
    reanalyze: str | None = Form(None),
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    record = _get_owned_analysis(analysis_id, user.id, session)
    record.exercise_name = exercise_name
    record.user_notes = user_notes.strip() if user_notes and user_notes.strip() else None

    if reanalyze == "yes":
        _safe_delete_static_file(record.annotated_path)
        raw_abs = os.path.join("app/static", record.media_path)
        annotated_rel, feedback = analyze_workout_media(raw_abs, exercise_name, UPLOAD_DIR)
        record.annotated_path = annotated_rel
        record.ai_feedback = feedback

    session.add(record)
    session.commit()
    return RedirectResponse(url="/form-check", status_code=303)


@router.post("/{analysis_id}/delete")
def delete_form_check(
    analysis_id: int,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    record = _get_owned_analysis(analysis_id, user.id, session)
    _safe_delete_static_file(record.media_path)
    _safe_delete_static_file(record.annotated_path)
    session.delete(record)
    session.commit()
    return RedirectResponse(url="/form-check", status_code=303)