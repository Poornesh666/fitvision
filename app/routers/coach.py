import json
from fastapi import APIRouter, Request, Form, Depends
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, select

from app.database import get_session
from app.models import User, BodyMeasurement, WorkoutSession, FormAnalysis
from app.security import get_current_user
from app.services.coach_service import generate_coach_reply
from app.services.redis_store import get_chat_history, clear_chat_history

router = APIRouter(prefix="/coach", tags=["AI Coach"])
templates = Jinja2Templates(directory="app/templates")


def _load_sidebar_summary(user: User, session: Session, analysis_id: int | None) -> dict:
    latest_body = session.exec(
        select(BodyMeasurement)
        .where(BodyMeasurement.user_id == user.id)
        .order_by(BodyMeasurement.recorded_at.desc())
    ).first()

    workout_count = len(
        session.exec(
            select(WorkoutSession.id).where(WorkoutSession.user_id == user.id)
        ).all()
    )

    focused_record = None
    focused_telemetry = None
    if analysis_id is not None:
        focused_record = session.exec(
            select(FormAnalysis).where(
                FormAnalysis.id == analysis_id,
                FormAnalysis.user_id == user.id,
            )
        ).first()
        if focused_record and focused_record.metrics_json:
            try:
                focused_telemetry = json.loads(focused_record.metrics_json)
            except Exception:
                focused_telemetry = None

    return {
        "latest_body": latest_body,
        "workout_count": workout_count,
        "focused_record": focused_record,
        "focused_telemetry": focused_telemetry,
    }


@router.get("")
def coach_page(
    request: Request,
    analysis_id: int | None = None,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    messages = get_chat_history(user.id, limit=12)
    summary = _load_sidebar_summary(user, session, analysis_id)

    return templates.TemplateResponse(
        request,
        "coach.html",
        {
            "user": user,
            "messages": messages,
            "analysis_id": analysis_id,
            **summary,
        },
    )


@router.post("/message")
def post_coach_message(
    request: Request,
    message: str = Form(...),
    analysis_id: str | None = Form(None),
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    parsed_analysis_id = int(analysis_id) if analysis_id and analysis_id.isdigit() else None
    generate_coach_reply(
        user=user,
        user_message=message,
        session=session,
        focused_analysis_id=parsed_analysis_id,
    )
    messages = get_chat_history(user.id, limit=12)
    return templates.TemplateResponse(
        request,
        "_chat_messages.html",
        {"messages": messages, "user": user},
    )


@router.post("/clear")
def reset_coach_chat(
    analysis_id: str | None = Form(None),
    user: User = Depends(get_current_user),
):
    clear_chat_history(user.id)
    target = f"/coach?analysis_id={analysis_id}" if analysis_id and analysis_id.isdigit() else "/coach"
    return RedirectResponse(url=target, status_code=303)