import os
import cv2
import mediapipe as mp
import numpy as np

from pathlib import Path
from ultralytics import YOLO

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"

MAX_FACES = int(os.getenv("MAX_FACES", "20"))
ENABLE_YOLO = os.getenv("ENABLE_YOLO_PERSON_DETECTION", "true").lower() == "true"

YOLO_MODEL = os.getenv("YOLO_MODEL", "yolov8n.pt")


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

    def detect(self, image: np.ndarray):

        height, width = image.shape[:2]

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

        face_result = self.face_detector.detect(mp_image)

        face_landmarks_data = []
        annotated = image.copy()

        faces = face_result.face_landmarks or []

        # Process every detected face
        for face_index, landmarks in enumerate(faces):

            points = []

            x_coordinates = []
            y_coordinates = []

            for landmark_index, landmark in enumerate(landmarks):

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

                # Draw every landmark
                cv2.circle(annotated, (x, y), 1, (0, 255, 0), -1)

            # Face bounding box based on landmarks
            x1 = max(0, min(x_coordinates))
            y1 = max(0, min(y_coordinates))
            x2 = min(width - 1, max(x_coordinates))
            y2 = min(height - 1, max(y_coordinates))

            # Draw face bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)

            # Label each face
            cv2.putText(
                annotated,
                f"Face {face_index + 1}",
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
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
                    "landmarks": points,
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
