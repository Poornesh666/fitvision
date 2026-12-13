import json
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sqlmodel import Session, select

from app.models import User, BodyMeasurement, WorkoutSession, FormAnalysis
from app.services.redis_store import append_chat_message, get_chat_history

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def _get_genai_client() -> genai.Client | None:
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def _parse_form_record(record: FormAnalysis) -> dict:
    """Extracts structured CV telemetry JSON or falls back to text summary for legacy rows."""
    base = {
        "analysis_id": record.id,
        "recorded_at": record.created_at.strftime("%Y-%m-%d %H:%M UTC"),
        "exercise": record.exercise_name,
        "user_notes": record.user_notes,
        "status": record.status,
    }
    if record.metrics_json:
        try:
            telemetry = json.loads(record.metrics_json)
            base["cv_telemetry"] = telemetry
            return base
        except Exception:
            pass
    base["coaching_summary"] = record.ai_feedback
    return base


def build_user_coaching_context(
    user: User,
    session: Session,
    focused_analysis_id: int | None = None,
) -> dict:
    """Assembles the user's live PostgreSQL biometrics, workouts, and CV form telemetry."""
    latest_body = session.exec(
        select(BodyMeasurement)
        .where(BodyMeasurement.user_id == user.id)
        .order_by(BodyMeasurement.recorded_at.desc())
    ).first()

    body_snapshot = None
    if latest_body:
        body_snapshot = {
            "recorded_at": latest_body.recorded_at.strftime("%Y-%m-%d"),
            "age": latest_body.age,
            "sex": latest_body.sex,
            "weight_kg": latest_body.weight_kg,
            "height_cm": latest_body.height_cm,
            "predicted_daily_calories": latest_body.predicted_calories,
            "waist_cm": latest_body.waist_cm,
            "chest_cm": latest_body.chest_cm,
        }

    recent_workouts = session.exec(
        select(WorkoutSession)
        .where(WorkoutSession.user_id == user.id)
        .order_by(WorkoutSession.performed_at.desc())
        .limit(5)
    ).all()

    workout_logs = []
    for w in recent_workouts:
        sorted_sets = sorted(w.sets, key=lambda s: (s.exercise_name, s.set_number))
        workout_logs.append({
            "date": w.performed_at.strftime("%Y-%m-%d"),
            "title": w.title,
            "notes": w.notes,
            "sets": [
                {
                    "exercise": s.exercise_name,
                    "set": s.set_number,
                    "weight_kg": s.weight_kg,
                    "reps": s.reps,
                    "rpe": s.rpe,
                }
                for s in sorted_sets
            ],
        })

    recent_forms = session.exec(
        select(FormAnalysis)
        .where(
            FormAnalysis.user_id == user.id,
            FormAnalysis.status.in_(["completed", "warning"]),
        )
        .order_by(FormAnalysis.created_at.desc())
        .limit(3)
    ).all()

    focused_form = None
    if focused_analysis_id is not None:
        target = session.exec(
            select(FormAnalysis).where(
                FormAnalysis.id == focused_analysis_id,
                FormAnalysis.user_id == user.id,
            )
        ).first()
        if target:
            focused_form = _parse_form_record(target)

    return {
        "athlete_name": user.full_name,
        "latest_body_metrics": body_snapshot,
        "recent_workouts": workout_logs,
        "focused_form_check": focused_form,
        "recent_form_checks": [_parse_form_record(f) for f in recent_forms],
    }


def _build_system_instruction(context_payload: dict) -> str:
    context_json = json.dumps(context_payload, indent=2)
    return (
        "You are FitVision Coach, an expert strength & conditioning, biomechanics, and sports nutrition assistant.\n"
        "You support TWO modes seamlessly in one conversation:\n"
        "1. General fitness, hypertrophy, programming, mobility, and nutrition questions.\n"
        "2. Personalized coaching grounded in the athlete's live FitVision database context below "
        "(body metrics, predicted daily calories, logged workout sets, and computer-vision joint-angle/rep JSON).\n\n"
        "Guidelines:\n"
        "- When the athlete asks about their workouts, calories, progress, or uploaded form checks, cite their exact numbers "
        "(e.g., weights, reps, RPE, min/max joint angles, in-range percentage) rather than giving generic advice.\n"
        "- If 'focused_form_check' is present, prioritize analyzing its cv_telemetry JSON when they ask about their video or form.\n"
        "- If a section of their profile is empty (null or []), answer using sound exercise science and briefly note what they can log in FitVision.\n"
        "- Keep responses concise, structured with short bullet points, actionable, and conversational for 2-way follow-up.\n"
        "- Never diagnose injuries or prescribe medical treatment; recommend a physical therapist or physician if they report sharp pain.\n\n"
        f"ATHLETE_CONTEXT_JSON:\n{context_json}"
    )


def generate_coach_reply(
    user: User,
    user_message: str,
    session: Session,
    focused_analysis_id: int | None = None,
) -> str:
    """Persists the user turn in Redis, queries Gemini with live DB context, and stores the reply."""
    cleaned_msg = user_message.strip()
    if not cleaned_msg:
        return "Ask a question about your training, nutrition, or latest form check."

    prior_history = get_chat_history(user.id, limit=12)
    append_chat_message(user.id, "user", cleaned_msg)

    client = _get_genai_client()
    if client is None:
        fallback = (
            "GEMINI_API_KEY is not configured on the server yet. "
            "Add your Google AI Studio key to Render Environment variables to activate live AI coaching."
        )
        append_chat_message(user.id, "assistant", fallback)
        return fallback

    context_payload = build_user_coaching_context(
        user=user,
        session=session,
        focused_analysis_id=focused_analysis_id,
    )
    system_instruction = _build_system_instruction(context_payload)

    contents: list[types.Content] = []
    for turn in prior_history:
        role = "user" if turn.get("role") == "user" else "model"
        text = (turn.get("content") or "").strip()
        if text:
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=text)])
            )

    contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=cleaned_msg)])
    )

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.5,
                max_output_tokens=750,
            ),
        )
        reply_text = (response.text or "").strip()
        if not reply_text:
            reply_text = "I couldn't generate a coaching response for that prompt—try rephrasing your question."
    except Exception as exc:
        reply_text = f"AI Coach temporarily unavailable ({exc}). Please try again in a moment."

    append_chat_message(user.id, "assistant", reply_text)
    return reply_text