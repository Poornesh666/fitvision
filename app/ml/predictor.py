from pathlib import Path
import numpy as np

GENDER_MAP = {"female": 0.0, "male": 1.0}
ACTIVITY_MULTIPLIERS = {"sedentary": 1.2, "lightly_active": 1.375, "moderately_active": 1.55, "very_active": 1.725}
GOAL_CONFIG = {
    "cut": ("Fat Loss (-450 kcal deficit)", -450, 2.1),
    "maintain": ("Maintenance / Recomp", 0, 1.8),
    "bulk": ("Lean Bulk (+350 kcal surplus)", 350, 1.8),
}


def estimate_nutrition(age, sex, weight_kg, height_cm, activity_level, goal):
    """Formula-based adult nutrition estimates, independent of the ANN."""
    if sex not in GENDER_MAP or activity_level not in ACTIVITY_MULTIPLIERS or goal not in GOAL_CONFIG:
        raise ValueError("Invalid nutrition option")
    if not np.isfinite([age, weight_kg, height_cm]).all() or age < 18 or min(weight_kg, height_cm) <= 0:
        raise ValueError("Enter valid adult measurements")
    bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + (5 if sex == "male" else -161)
    tdee = bmr * ACTIVITY_MULTIPLIERS[activity_level]
    label, delta, protein = GOAL_CONFIG[goal]
    return {"bmr": round(bmr), "tdee": round(tdee), "goal_label": label,
            "recommended_kcal": max(1200, round(tdee + delta)),
            "recommended_protein": round(weight_kg * protein)}


class CaloriePredictor:
    """NumPy inference for the PyTorch-trained exercise calorie ANN."""

    def __init__(self, artifacts_dir="ml_artifacts/calorie_burn"):
        path = Path(artifacts_dir)
        shapes = {"fc1.weight": (128, 7), "fc1.bias": (128,),
                  "fc2.weight": (64, 128), "fc2.bias": (64,),
                  "fc3.weight": (1, 64), "fc3.bias": (1,)}
        with np.load(path / "calorie_weights.npz", allow_pickle=False) as data:
            self.weights = {k: np.asarray(data[k], dtype=np.float32) for k in shapes}
        for k, shape in shapes.items():
            if self.weights[k].shape != shape or not np.isfinite(self.weights[k]).all():
                raise ValueError(f"Invalid model parameter: {k}")
        with np.load(path / "scaler.npz", allow_pickle=False) as data:
            self.mean = np.asarray(data["mean"], dtype=np.float64)
            self.scale = np.asarray(data["scale"], dtype=np.float64)
        if (self.mean.shape != (7,) or self.scale.shape != (7,) or
                not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or
                np.any(self.scale <= 0)):
            raise ValueError("Invalid scaler parameters")

    def _forward(self, batch):
        x = ((np.asarray(batch, dtype=np.float64) - self.mean) / self.scale).astype(np.float32)
        for i in (1, 2, 3):
            x = x @ self.weights[f"fc{i}.weight"].T + self.weights[f"fc{i}.bias"]
            if i < 3:
                x = np.maximum(0, x)
        return x

    def predict(self, sex, age, height_cm, weight_kg, duration_min, heart_rate, body_temp):
        if sex not in GENDER_MAP:
            raise ValueError("Invalid gender")
        row = [GENDER_MAP[sex], age, height_cm, weight_kg, duration_min, heart_rate, body_temp]
        if not np.isfinite(row).all() or min(row[1:]) <= 0:
            raise ValueError("Enter finite positive measurements")
        value = float(self._forward([row])[0, 0])
        if not np.isfinite(value):
            raise ValueError("Prediction is not finite")
        return max(0.0, value)
