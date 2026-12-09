import keras
import numpy as np


GENDER_MAP = {"female": 0.0, "male": 1.0}
ACTIVITY_MAP = {
    "sedentary": 0.0,
    "lightly_active": 1.0,
    "moderately_active": 2.0,
    "very_active": 3.0,
}


class CaloriePredictor:
    """Encapsulates Keras inference for single scenarios and vectorized calorie sweeps."""

    def __init__(self, model_path: str):
        self.model = keras.models.load_model(model_path)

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
        """Runs a single (1, 7) forward pass in the exact training feature order."""
        row = [
            float(daily_calories),
            float(protein_g),
            float(sleep_hours),
            float(weight_kg),
            float(age),
            GENDER_MAP.get(sex.lower(), 1.0),
            ACTIVITY_MAP.get(activity_level.lower(), 1.0),
        ]
        input_tensor = np.array([row], dtype=np.float32)
        prediction = self.model.predict(input_tensor, verbose=0)
        return round(float(prediction[0][0]), 2)

    def simulate_calorie_options(
        self,
        protein_g: float,
        sleep_hours: float,
        weight_kg: float,
        age: int,
        sex: str,
        activity_level: str,
        min_kcal: int = 1500,
        max_kcal: int = 3800,
        step_kcal: int = 250,
    ) -> list[dict]:
        """Evaluates multiple calorie intakes in ONE vectorized (N, 7) batch call."""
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

        predictions = self.model.predict(batch, verbose=0).flatten()
        return [
            {"calories": kcal, "predicted_value": round(float(pred), 2)}
            for kcal, pred in zip(calorie_grid, predictions)
        ]