import keras
import numpy as np


class CaloriePredictor:
    """Encapsulates Keras model loading, input validation, and inference."""

    EXPECTED_FEATURES = 7

    def __init__(self, model_path: str):
        self.model = keras.models.load_model(model_path)

    def predict(self, features: list[float]) -> float:
        if len(features) != self.EXPECTED_FEATURES:
            raise ValueError(
                f"Expected {self.EXPECTED_FEATURES} features, received {len(features)}."
            )

        # Reshape into a batch of 1: shape (1, 7) with float32 dtype matching the InputLayer
        input_tensor = np.array([features], dtype=np.float32)

        # verbose=0 suppresses progress-bar stdout printing on every web request
        prediction = self.model.predict(input_tensor, verbose=0)
        return round(float(prediction[0][0]), 1)