
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Model paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "activity_model.keras"
CLASS_PATH = BASE_DIR / "models" / "activity_classes.txt"

model = None
class_names = []


def load_activity_model():
    global model, class_names

    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Activity model not found: {MODEL_PATH}"
            )

        model = load_model(MODEL_PATH)

        if not CLASS_PATH.exists():
            raise FileNotFoundError(
                f"Activity classes not found: {CLASS_PATH}"
            )

        class_names = CLASS_PATH.read_text(
            encoding="utf-8"
        ).splitlines()

    return model


def predict_activity(frame):
    global model, class_names

    try:
        current_model = load_activity_model()

        if frame is None or frame.size == 0:
            return {
                "label": "No frame",
                "confidence": 0
            }

        # Convert BGR to RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Resize to MobileNetV2 input size
        image = cv2.resize(image, (160, 160))

        # MobileNetV2 preprocessing: pixels mapped to [-1, 1]
        image = image.astype("float32")
        image = preprocess_input(image)

        # Predict activity
        predictions = current_model.predict(
            np.expand_dims(image, axis=0),
            verbose=0
        )[0]

        index = int(np.argmax(predictions))

        label = (
            class_names[index]
            if index < len(class_names)
            else "Unknown"
        )

        confidence = round(
            float(predictions[index]) * 100, 2
        )

        return {
            "label": label,
            "confidence": confidence
        }

    except Exception as error:
        print("Activity recognition error:", error)

        return {
            "label": "Activity error",
            "confidence": 0
        }
