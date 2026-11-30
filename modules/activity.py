
from pathlib import Path
from collections import deque
import time
import cv2
import numpy as np
import mediapipe as mp

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "activity_model.keras"
CLASS_PATH = BASE_DIR / "models" / "activity_classes.txt"
POSE_PATH = BASE_DIR / "models" / "pose_landmarker_lite.task"

model = None
class_names = []

pose_detector = None
movement_history = deque(maxlen=12)


def load_activity_model():
    global model, class_names

    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Activity model not found")

        model = load_model(MODEL_PATH)

        if not CLASS_PATH.exists():
            raise FileNotFoundError("Activity classes file not found")

        class_names = CLASS_PATH.read_text(
            encoding="utf-8"
        ).splitlines()

    return model


def load_pose_detector():
    global pose_detector

    if pose_detector is None:
        if not POSE_PATH.exists():
            raise FileNotFoundError("Pose Landmarker model not found")

        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(POSE_PATH)
            ),
            running_mode=RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        pose_detector = PoseLandmarker.create_from_options(options)

    return pose_detector


def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
              np.arctan2(a[1] - b[1], a[0] - b[0])

    angle = abs(radians * 180.0 / np.pi)

    if angle > 180:
        angle = 360 - angle

    return angle


def detect_pose_activity(frame):
    global movement_history

    detector = load_pose_detector()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect(mp_image)

    if not result.pose_landmarks:
        movement_history.clear()
        return None

    landmarks = result.pose_landmarks[0]

    # Required body landmarks
    left_hip = landmarks[23]
    left_knee = landmarks[25]
    left_ankle = landmarks[27]

    right_hip = landmarks[24]
    right_knee = landmarks[26]
    right_ankle = landmarks[28]

    # Check landmark visibility
    required = [
        left_hip, left_knee, left_ankle,
        right_hip, right_knee, right_ankle
    ]

    if any(point.visibility < 0.5 for point in required):
        return None

    left_angle = calculate_angle(
        (left_hip.x, left_hip.y),
        (left_knee.x, left_knee.y),
        (left_ankle.x, left_ankle.y)
    )

    right_angle = calculate_angle(
        (right_hip.x, right_hip.y),
        (right_knee.x, right_knee.y),
        (right_ankle.x, right_ankle.y)
    )

    # Track ankle movement across frames
    ankle_position = (
        (left_ankle.x + right_ankle.x) / 2,
        (left_ankle.y + right_ankle.y) / 2
    )

    movement_history.append((time.monotonic(), ankle_position))

    if len(movement_history) >= 8:
        positions = [item[1] for item in movement_history]

        movement = sum(
            np.linalg.norm(
                np.array(positions[i]) - np.array(positions[i - 1])
            )
            for i in range(1, len(positions))
        )

        if movement > 0.12:
            return {
                "label": "walking",
                "confidence": 85.0
            }

    # Sitting: knees are usually more bent
    if left_angle < 140 and right_angle < 140:
        return {
            "label": "sitting",
            "confidence": 85.0
        }

    # Standing: both knees are relatively straight
    if left_angle > 150 and right_angle > 150:
        return {
            "label": "standing",
            "confidence": 85.0
        }

    return None


def predict_activity(frame):
    try:
        if frame is None or frame.size == 0:
            return {"label": "No frame", "confidence": 0}

        # First try pose-based activity recognition
        pose_result = detect_pose_activity(frame)

        if pose_result is not None:
            return pose_result

        # Use MobileNetV2 for the remaining trained activities
        current_model = load_activity_model()

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (160, 160))
        image = image.astype("float32")

        image = preprocess_input(image)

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
