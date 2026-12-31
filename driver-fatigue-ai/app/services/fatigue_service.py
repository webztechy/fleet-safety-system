import os
import cv2
import mediapipe as mp
import numpy as np

from pathlib import Path
from ultralytics import YOLO

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from app.services.fatigue_risk import calculate_fatigue_risk

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"

MAX_FACES = int(os.getenv("MAX_FACES", "20"))
ENABLE_YOLO = os.getenv("ENABLE_YOLO_PERSON_DETECTION", "true").lower() == "true"

YOLO_MODEL = os.getenv("YOLO_MODEL", "yolov8n.pt")


LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

MOUTH = [13, 14, 61, 291]

EAR_THRESHOLD = 0.20
MAR_THRESHOLD = 0.60


class FatigueDetectionService:

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Face Landmarker model not found: {MODEL_PATH}")

        base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=MAX_FACES,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

        self.face_detector = vision.FaceLandmarker.create_from_options(options)

        self.person_detector = None

        if ENABLE_YOLO:
            self.person_detector = YOLO(YOLO_MODEL)

    def get_points(self, face, indexes, width, height):
        points = []

        for index in indexes:
            landmark = face[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            points.append((x, y))

        return np.array(points, dtype=np.float32)

    def calculate_ear(self, eye):
        vertical_1 = np.linalg.norm(eye[1] - eye[5])
        vertical_2 = np.linalg.norm(eye[2] - eye[4])
        horizontal = np.linalg.norm(eye[0] - eye[3])

        if horizontal == 0:
            return 0.0

        return float((vertical_1 + vertical_2) / (2.0 * horizontal))

    def calculate_mar(self, mouth):
        vertical = np.linalg.norm(mouth[0] - mouth[1])
        horizontal = np.linalg.norm(mouth[2] - mouth[3])

        if horizontal == 0:
            return 0.0

        return float(vertical / horizontal)

    def detect(self, image: np.ndarray):

        height, width = image.shape[:2]

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

        face_result = self.face_detector.detect(mp_image)

        face_landmarks_data = []
        annotated = image.copy()

        faces = face_result.face_landmarks or []

        # Process every detected face
        for face_index, face in enumerate(faces):

            points = []

            x_coordinates = []
            y_coordinates = []

            # Extract every face landmark
            for landmark_index, landmark in enumerate(face):

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                x_coordinates.append(x)
                y_coordinates.append(y)

                points.append(
                    {
                        "index": landmark_index,
                        "x": x,
                        "y": y,
                        "z": float(landmark.z),
                        "x_normalized": float(landmark.x),
                        "y_normalized": float(landmark.y),
                    }
                )

                cv2.circle(annotated, (x, y), 1, (0, 255, 0), -1)

            # Calculate face bounding box
            x1 = max(0, min(x_coordinates))
            y1 = max(0, min(y_coordinates))
            x2 = min(width - 1, max(x_coordinates))
            y2 = min(height - 1, max(y_coordinates))

            # Extract eye and mouth points
            left_eye = self.get_points(face, LEFT_EYE, width, height)
            right_eye = self.get_points(face, RIGHT_EYE, width, height)
            mouth = self.get_points(face, MOUTH, width, height)

            # Calculate EAR
            left_ear = self.calculate_ear(left_eye)
            right_ear = self.calculate_ear(right_eye)

            average_ear = (left_ear + right_ear) / 2.0

            # Calculate MAR
            mar = self.calculate_mar(mouth)

            # Basic visual indicators (not a fatigue diagnosis)
            eye_status = "POSSIBLE_EYE_CLOSURE" if average_ear < 0.20 else "EYES_OPEN"
            mouth_status = "POSSIBLE_YAWNING" if mar > 0.60 else "NORMAL"

            detections = []

            if average_ear < EAR_THRESHOLD:
                detections.append("POSSIBLE_EYE_CLOSURE")

            if mar > MAR_THRESHOLD:
                detections.append("POSSIBLE_YAWNING")

            if "POSSIBLE_EYE_CLOSURE" in detections:
                assessment = "POSSIBLE_FATIGUE_SIGNS"
            else:
                assessment = "NO_OBVIOUS_EYE_CLOSURE"

            # Calculate fatigue risk for this face
            risk = calculate_fatigue_risk(
                eye_ear=average_ear, mouth_mar=mar, detections=detections
            )

            # Calculating Risk
            cv2.putText(
                annotated,
                f"Risk: {risk['fatigue_level']} " f"({risk['fatigue_score']}%)",
                (x1, min(height - 10, y2 + 40)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (
                    (0, 0, 255)
                    if risk["fatigue_level"] == "HIGH"
                    else (
                        (0, 165, 255)
                        if risk["fatigue_level"] == "MEDIUM"
                        else (0, 255, 0)
                    )
                ),
                2,
            )

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)

            # Draw face label
            cv2.putText(
                annotated,
                f"Face {face_index + 1}",
                (x1, max(25, y1 - 35)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2,
            )

            # Draw EAR and MAR values
            cv2.putText(
                annotated,
                f"EAR: {average_ear:.3f}",
                (x1, max(25, y1 - 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2,
            )

            cv2.putText(
                annotated,
                f"MAR: {mar:.3f}",
                (x1, y2 + 20 if y2 + 20 < height else y2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2,
            )

            face_landmarks_data.append(
                {
                    "face_id": face_index + 1,
                    "landmark_count": len(points),
                    "bounding_box": {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    },
                    "fatigue_assessment": assessment,
                    "message": (
                        "Possible fatigue signs detected"
                        if assessment == "POSSIBLE_FATIGUE_SIGNS"
                        else "No obvious eye closure detected"
                    ),
                    "metrics": {
                        "left_ear": round(left_ear, 4),
                        "right_ear": round(right_ear, 4),
                        "average_ear": round(average_ear, 4),
                        "mar": round(mar, 4),
                    },
                    "thresholds": {"ear": EAR_THRESHOLD, "mar": MAR_THRESHOLD},
                    "detections": detections,
                    "indicators": {
                        "eye_status": eye_status,
                        "mouth_status": mouth_status,
                    },
                    "fatigue": risk,
                    # "landmarks": points,
                }
            )

        # Optional YOLO person detection
        person_count = 0
        persons = []

        if self.person_detector is not None:

            results = self.person_detector.predict(
                source=image,
                classes=[0],  # COCO class 0 = person
                conf=0.40,
                verbose=False,
            )

            for result in results:

                if result.boxes is None:
                    continue

                for box in result.boxes:

                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

                    confidence = float(box.conf[0].cpu().numpy())

                    person_count += 1
                    persons.append(
                        {
                            "person_id": person_count,
                            "confidence": round(confidence, 4),
                            "bounding_box": {
                                "x1": x1,
                                "y1": y1,
                                "x2": x2,
                                "y2": y2,
                            },
                        }
                    )

                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 165, 255), 2)

                    cv2.putText(
                        annotated,
                        f"Person {person_count}",
                        (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 165, 255),
                        2,
                    )

        # Display totals
        cv2.putText(
            annotated,
            f"Faces: {len(faces)} | Persons: {person_count}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
        )

        return {
            "face_count": len(faces),
            "person_count": person_count,
            "faces": face_landmarks_data,
            "persons": persons,
            "annotated_image": annotated,
        }

    def close(self):
        self.face_detector.close()
