from fastapi import APIRouter, Request, Form, Depends, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, select

from app.database import get_session
from app.ml.predictor import estimate_nutrition
from app.models import User, BodyMeasurement
from app.security import get_current_user

router = APIRouter(prefix="/measurements", tags=["Measurements"])
templates = Jinja2Templates(directory="app/templates")


def parse_optional_float(raw_value: str | None) -> float | None:
    if raw_value is None or raw_value.strip() == "":
        return None
    return float(raw_value)


def _get_owned_measurement(
    measurement_id: int,
    user_id: int,
    session: Session,
) -> BodyMeasurement:
    entry = session.exec(
        select(BodyMeasurement).where(
            BodyMeasurement.id == measurement_id,
            BodyMeasurement.user_id == user_id,
        )
    ).first()
    if not entry:
        raise HTTPException(status_code=404, detail="Check-in not found.")
    return entry


@router.get("")
def measurements_page(
    request: Request,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    history = session.exec(
        select(BodyMeasurement)
        .where(BodyMeasurement.user_id == user.id)
        .order_by(BodyMeasurement.recorded_at.desc())
    ).all()

    latest = history[0] if history else None
    previous = history[1] if len(history) > 1 else None

    weight_delta = (
        round(latest.weight_kg - previous.weight_kg, 1)
        if latest and previous
        else None
    )
    waist_delta = (
        round(latest.waist_cm - previous.waist_cm, 1)
        if latest and previous and latest.waist_cm and previous.waist_cm
        else None
    )

    return templates.TemplateResponse(
        request,
        "measurements.html",
        {
            "user": user,
            "history": history,
            "latest": latest,
            "weight_delta": weight_delta,
            "waist_delta": waist_delta,
        },
    )


@router.post("/estimate")
def estimate_goal_calories_htmx(
    request: Request,
    age: int = Form(..., ge=18, le=100),
    sex: str = Form(...),
    weight_kg: float = Form(..., gt=0, le=300),
    height_cm: float = Form(..., gt=0, le=250),
    activity_level: str = Form(...),
    goal: str = Form(...),
    user: User = Depends(get_current_user),
):
    try:
        result = estimate_nutrition(age, sex, weight_kg, height_cm, activity_level, goal)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return templates.TemplateResponse(request, "_prediction_card.html", {
        "daily_calories": result["recommended_kcal"],
        "protein_g": result["recommended_protein"],
        "bmr": result["bmr"], "tdee": result["tdee"], "goal_label": result["goal_label"],
    })


@router.post("/exercise-calories")
def exercise_calories(
    request: Request,
    sex: str = Form(...),
    age: int = Form(..., ge=18, le=100),
    height_cm: float = Form(..., ge=100, le=250),
    weight_kg: float = Form(..., ge=30, le=300),
    duration_min: float = Form(..., gt=0, le=30),
    heart_rate: float = Form(..., ge=40, le=220),
    body_temp: float = Form(..., ge=36, le=42),
    user: User = Depends(get_current_user),
):
    predictor = request.app.state.calorie_predictor
    if predictor is None:
        return templates.TemplateResponse(request, "_exercise_calories.html", {"error": "Exercise model unavailable."})
    try:
        calories = predictor.predict(sex, age, height_cm, weight_kg, duration_min, heart_rate, body_temp)
    except ValueError as exc:
        return templates.TemplateResponse(request, "_exercise_calories.html", {"error": str(exc)})
    return templates.TemplateResponse(request, "_exercise_calories.html", {"calories": calories})


@router.post("")
def log_measurement(
    age: int = Form(...),
    sex: str = Form(...),
    weight_kg: float = Form(...),
    height_cm: float = Form(...),
    predicted_calories: str | None = Form(None),
    neck_cm: str | None = Form(None),
    shoulders_cm: str | None = Form(None),
    chest_cm: str | None = Form(None),
    waist_cm: str | None = Form(None),
    hips_cm: str | None = Form(None),
    biceps_left_cm: str | None = Form(None),
    biceps_right_cm: str | None = Form(None),
    forearm_cm: str | None = Form(None),
    thigh_left_cm: str | None = Form(None),
    thigh_right_cm: str | None = Form(None),
    calf_left_cm: str | None = Form(None),
    calf_right_cm: str | None = Form(None),
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    entry = BodyMeasurement(
        user_id=user.id,
        age=age,
        sex=sex.lower(),
        weight_kg=weight_kg,
        height_cm=height_cm,
        predicted_calories=parse_optional_float(predicted_calories),
        neck_cm=parse_optional_float(neck_cm),
        shoulders_cm=parse_optional_float(shoulders_cm),
        chest_cm=parse_optional_float(chest_cm),
        waist_cm=parse_optional_float(waist_cm),
        hips_cm=parse_optional_float(hips_cm),
        biceps_left_cm=parse_optional_float(biceps_left_cm),
        biceps_right_cm=parse_optional_float(biceps_right_cm),
        forearm_cm=parse_optional_float(forearm_cm),
        thigh_left_cm=parse_optional_float(thigh_left_cm),
        thigh_right_cm=parse_optional_float(thigh_right_cm),
        calf_left_cm=parse_optional_float(calf_left_cm),
        calf_right_cm=parse_optional_float(calf_right_cm),
    )
    session.add(entry)
    session.commit()
    return RedirectResponse(url="/measurements", status_code=303)


@router.get("/{measurement_id}/edit")
def edit_measurement_page(
    request: Request,
    measurement_id: int,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    entry = _get_owned_measurement(measurement_id, user.id, session)
    return templates.TemplateResponse(
        request,
        "edit_measurement.html",
        {"user": user, "entry": entry},
    )


@router.post("/{measurement_id}/edit")
def update_measurement(
    measurement_id: int,
    age: int = Form(...),
    sex: str = Form(...),
    weight_kg: float = Form(...),
    height_cm: float = Form(...),
    predicted_calories: str | None = Form(None),
    neck_cm: str | None = Form(None),
    shoulders_cm: str | None = Form(None),
    chest_cm: str | None = Form(None),
    waist_cm: str | None = Form(None),
    hips_cm: str | None = Form(None),
    biceps_left_cm: str | None = Form(None),
    biceps_right_cm: str | None = Form(None),
    forearm_cm: str | None = Form(None),
    thigh_left_cm: str | None = Form(None),
    thigh_right_cm: str | None = Form(None),
    calf_left_cm: str | None = Form(None),
    calf_right_cm: str | None = Form(None),
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    entry = _get_owned_measurement(measurement_id, user.id, session)
    entry.age = age
    entry.sex = sex.lower()
    entry.weight_kg = weight_kg
    entry.height_cm = height_cm
    entry.predicted_calories = parse_optional_float(predicted_calories)
    entry.neck_cm = parse_optional_float(neck_cm)
    entry.shoulders_cm = parse_optional_float(shoulders_cm)
    entry.chest_cm = parse_optional_float(chest_cm)
    entry.waist_cm = parse_optional_float(waist_cm)
    entry.hips_cm = parse_optional_float(hips_cm)
    entry.biceps_left_cm = parse_optional_float(biceps_left_cm)
    entry.biceps_right_cm = parse_optional_float(biceps_right_cm)
    entry.forearm_cm = parse_optional_float(forearm_cm)
    entry.thigh_left_cm = parse_optional_float(thigh_left_cm)
    entry.thigh_right_cm = parse_optional_float(thigh_right_cm)
    entry.calf_left_cm = parse_optional_float(calf_left_cm)
    entry.calf_right_cm = parse_optional_float(calf_right_cm)

    session.add(entry)
    session.commit()
    return RedirectResponse(url="/measurements", status_code=303)


@router.post("/{measurement_id}/delete")
def delete_measurement(
    measurement_id: int,
    user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    entry = _get_owned_measurement(measurement_id, user.id, session)
    session.delete(entry)
    session.commit()
    return RedirectResponse(url="/measurements", status_code=303)