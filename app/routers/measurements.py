from fastapi import APIRouter, Request, Form, Depends, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, select

from app.database import get_session
from app.models import User, BodyMeasurement
from app.security import get_current_user

router = APIRouter(prefix="/measurements", tags=["Measurements"])
templates = Jinja2Templates(directory="app/templates")


def parse_optional_float(raw_value: str | None) -> float | None:
    if raw_value is None or raw_value.strip() == "":
        return None
    return float(raw_value)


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


@router.post("/predict")
def predict_calories_htmx(
    request: Request,
    age: int = Form(...),
    sex: str = Form(...),
    weight_kg: float = Form(...),
    daily_calories: float = Form(...),
    protein_g: float = Form(...),
    sleep_hours: float = Form(...),
    activity_level: str = Form(...),
    user: User = Depends(get_current_user),
):
    predictor = request.app.state.calorie_predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail="ML model is currently unavailable.")

    direct_prediction = predictor.predict_outcome(
        daily_calories=daily_calories,
        protein_g=protein_g,
        sleep_hours=sleep_hours,
        weight_kg=weight_kg,
        age=age,
        sex=sex,
        activity_level=activity_level,
    )

    sweep = predictor.simulate_calorie_options(
        protein_g=protein_g,
        sleep_hours=sleep_hours,
        weight_kg=weight_kg,
        age=age,
        sex=sex,
        activity_level=activity_level,
    )

    return templates.TemplateResponse(
        request,
        "_prediction_card.html",
        {
            "daily_calories": int(daily_calories),
            "protein_g": int(protein_g),
            "direct_prediction": direct_prediction,
            "sweep": sweep,
        },
    )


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