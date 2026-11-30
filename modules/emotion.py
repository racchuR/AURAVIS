
from pathlib import Path
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Trained model location
MODEL_PATH = Path("models/emotion_model.keras")

# IMPORTANT: Must match training folder order
EMOTIONS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

# Load model only once
model = None

# Face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)


def predict_emotion(frame):
    global model

    # Load trained model
    if model is None:
        if not MODEL_PATH.exists():
            return {
                "label": "Model not found",
                "confidence": 0,
                "message": "Check models/emotion_model.keras"
            }

        model = load_model(MODEL_PATH)

    # Convert camera image to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if len(faces) == 0:
        return {
            "label": "No face",
            "confidence": 0
        }

    # Select the largest detected face
    x, y, w, h = max(
        faces,
        key=lambda box: box[2] * box[3]
    )

    # Crop and resize face
    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, (48, 48))

    # Prepare image for CNN
    face = face.astype("float32")
    face = face.reshape(1, 48, 48, 1)

    # Predict emotion
    scores = model.predict(face, verbose=0)[0]

    index = int(np.argmax(scores))

    return {
        "label": EMOTIONS[index],
        "confidence": round(
            float(scores[index]) * 100, 2
        )
    }
