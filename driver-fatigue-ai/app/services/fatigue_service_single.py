import cv2
import numpy as np

from pathlib import Path

import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

MOUTH = [13, 14, 61, 291]

EAR_THRESHOLD = 0.20
MAR_THRESHOLD = 0.60


class FatigueDetectionService:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Face model not found: {MODEL_PATH}")

        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
        )

        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    @staticmethod
    def distance(p1, p2):

        return np.linalg.norm(np.array(p1) - np.array(p2))

    @staticmethod
    def get_points(face, indices, width, height):

        return [(face[index].x * width, face[index].y * height) for index in indices]

    def calculate_ear(self, eye):

        vertical1 = self.distance(eye[1], eye[5])
        vertical2 = self.distance(eye[2], eye[4])

        horizontal = self.distance(eye[0], eye[3])

        if horizontal == 0:
            return 0.0

        return (vertical1 + vertical2) / (2.0 * horizontal)

    def calculate_mar(self, mouth):

        vertical = self.distance(mouth[0], mouth[1])
        horizontal = self.distance(mouth[2], mouth[3])

        if horizontal == 0:
            return 0.0

        return vertical / horizontal


    def calculate_fatigue_risk(
        eye_ear: float,
        mouth_mar: float,
        detections: list
    ):

        score = 0

        # Eye closure indicator
        if eye_ear < 0.20:
            score += 70

        # Possible yawning indicator
        if mouth_mar > 0.60:
            score += 20

        # Additional visual indicators
        if "POSSIBLE_EYE_CLOSURE" in detections:
            score += 10

        score = min(score, 100)

        if score >= 70:
            level = "HIGH"

        elif score >= 30:
            level = "MEDIUM"

        else:
            level = "LOW"

        return {
            "fatigue_score": score,
            "fatigue_level": level
        }


    def detect(self, image_bytes: bytes):

        image_array = np.frombuffer(image_bytes, dtype=np.uint8)

        frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if frame is None:
            raise ValueError("Invalid image file")

        height, width = frame.shape[:2]

        # Convert BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Ensure contiguous uint8 array
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)

        # Correct MediaPipe Tasks API
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        results = self.landmarker.detect(mp_image)

        if not results.face_landmarks:
            return {
                "face_detected": False,
                "fatigue_assessment": "INCONCLUSIVE",
                "message": "No face detected",
                "metrics": None,
                "detections": [],
            }

        face = results.face_landmarks[0]

        left_eye = self.get_points(face, LEFT_EYE, width, height)
        right_eye = self.get_points(face, RIGHT_EYE, width, height)
        mouth = self.get_points(face, MOUTH, width, height)

        left_ear = self.calculate_ear(left_eye)
        right_ear = self.calculate_ear(right_eye)

        average_ear = (left_ear + right_ear) / 2.0

        mar = self.calculate_mar(mouth)

    
        detections = []

        if average_ear < EAR_THRESHOLD:
            detections.append("POSSIBLE_EYE_CLOSURE")

        if mar > MAR_THRESHOLD:
            detections.append("POSSIBLE_YAWNING")

        if "POSSIBLE_EYE_CLOSURE" in detections:
            assessment = "POSSIBLE_FATIGUE_SIGNS"
        else:
            assessment = "NO_OBVIOUS_EYE_CLOSURE"

        return {
            "face_detected": True,
            "fatigue_assessment": assessment,
            "message": (
                "Possible fatigue signs detected"
                if assessment == "POSSIBLE_FATIGUE_SIGNS"
                else "No obvious eye closure detected"
            ),
            "metrics": {
                "left_eye_ear": round(left_ear, 4),
                "right_eye_ear": round(right_ear, 4),
                "average_ear": round(average_ear, 4),
                "mouth_mar": round(mar, 4),
            },
            "thresholds": {"ear": EAR_THRESHOLD, "mar": MAR_THRESHOLD},
            "detections": detections,
        }

    def close(self):
        self.landmarker.close()
