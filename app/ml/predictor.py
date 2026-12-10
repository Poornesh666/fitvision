import json
import os
import numpy as np

GENDER_MAP = {"female": 0.0, "male": 1.0}
ACTIVITY_MAP = {
    "sedentary": 0.0,
    "lightly_active": 1.0,
    "moderately_active": 2.0,
    "very_active": 3.0,
}
ACTIVITY_MULTIPLIERS = {
    "sedentary": 1.2,
    "lightly_active": 1.375,
    "moderately_active": 1.55,
    "very_active": 1.725,
}
GOAL_CONFIG = {
    "cut": {"label": "Fat Loss (-450 kcal deficit)", "kcal_delta": -450, "protein_per_kg": 2.1},
    "maintain": {"label": "Maintenance / Recomp", "kcal_delta": 0, "protein_per_kg": 1.8},
    "bulk": {"label": "Lean Bulk (+350 kcal surplus)", "kcal_delta": 350, "protein_per_kg": 1.8},
}


class CaloriePredictor:
    """Lightweight NumPy inference engine for the exported Keras calorie neural network."""

    def __init__(self, artifacts_dir: str = "ml_artifacts"):
        if artifacts_dir.endswith(".keras"):
            artifacts_dir = os.path.dirname(artifacts_dir) or "ml_artifacts"

        arch_path = os.path.join(artifacts_dir, "calorie_arch.json")
        weights_path = os.path.join(artifacts_dir, "calorie_weights.npz")

        with open(arch_path, "r", encoding="utf-8") as f:
            self.arch = json.load(f)
        with np.load(weights_path) as data:
            self.weights = {k: data[k] for k in data.files}

    def _forward(self, batch: np.ndarray) -> np.ndarray:
        x = batch.astype(np.float32)
        for spec in self.arch:
            i = spec["idx"]
            if spec["type"] == "Normalization":
                mean = self.weights[f"l{i}_mean"]
                var = self.weights[f"l{i}_var"]
                x = (x - mean) / np.sqrt(np.maximum(var, 1e-7))
            elif spec["type"] == "Dense":
                x = x @ self.weights[f"l{i}_kernel"] + self.weights[f"l{i}_bias"]
                act = spec.get("activation", "linear")
                if act == "relu":
                    x = np.maximum(0.0, x)
                elif act == "tanh":
                    x = np.tanh(x)
                elif act == "sigmoid":
                    x = 1.0 / (1.0 + np.exp(-x))
        return x

    def predict_outcome(
        self,
        daily_calories: float,
        protein_g: float,
        sleep_hours: float,
        weight_kg: float,
        age: int,
        sex: str,
        activity_level: str,
    ) -> float:
        row = [
            float(daily_calories),
            float(protein_g),
            float(sleep_hours),
            float(weight_kg),
            float(age),
            GENDER_MAP.get(sex.lower(), 1.0),
            ACTIVITY_MAP.get(activity_level.lower(), 1.0),
        ]
        prediction = self._forward(np.array([row], dtype=np.float32))
        return round(float(prediction[0][0]), 2)

    def estimate_from_demographics(
        self,
        age: int,
        sex: str,
        weight_kg: float,
        height_cm: float,
        activity_level: str,
        goal: str,
        sleep_hours: float = 7.5,
    ) -> dict:
        sex_clean = sex.lower()
        sex_offset = 5.0 if sex_clean == "male" else -161.0
        bmr = (10.0 * weight_kg) + (6.25 * height_cm) - (5.0 * age) + sex_offset

        multiplier = ACTIVITY_MULTIPLIERS.get(activity_level.lower(), 1.55)
        tdee = bmr * multiplier

        goal_info = GOAL_CONFIG.get(goal.lower(), GOAL_CONFIG["maintain"])
        recommended_kcal = max(1200, round(tdee + goal_info["kcal_delta"]))
        recommended_protein = round(weight_kg * goal_info["protein_per_kg"])

        predicted_weight_change = self.predict_outcome(
            daily_calories=recommended_kcal,
            protein_g=recommended_protein,
            sleep_hours=sleep_hours,
            weight_kg=weight_kg,
            age=age,
            sex=sex_clean,
            activity_level=activity_level,
        )

        return {
            "bmr": round(bmr),
            "tdee": round(tdee),
            "goal_label": goal_info["label"],
            "recommended_kcal": recommended_kcal,
            "recommended_protein": recommended_protein,
            "predicted_weight_change": predicted_weight_change,
        }

    def simulate_calorie_options(
        self,
        protein_g: float,
        sleep_hours: float,
        weight_kg: float,
        age: int,
        sex: str,
        activity_level: str,
        min_kcal: int = 1500,
        max_kcal: int = 3750,
        step_kcal: int = 250,
    ) -> list[dict]:
        calorie_grid = list(range(min_kcal, max_kcal + 1, step_kcal))
        gender_val = GENDER_MAP.get(sex.lower(), 1.0)
        activity_val = ACTIVITY_MAP.get(activity_level.lower(), 1.0)

        batch = np.array(
            [
                [
                    float(kcal),
                    float(protein_g),
                    float(sleep_hours),
                    float(weight_kg),
                    float(age),
                    gender_val,
                    activity_val,
                ]
                for kcal in calorie_grid
            ],
            dtype=np.float32,
        )

        predictions = self._forward(batch).flatten()
        return [
            {"calories": kcal, "predicted_value": round(float(pred), 2)}
            for kcal, pred in zip(calorie_grid, predictions)
        ]