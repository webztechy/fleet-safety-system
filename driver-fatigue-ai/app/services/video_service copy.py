import cv2
import os
import uuid

from pathlib import Path
from collections import defaultdict

from app.services.fatigue_service import FatigueDetectionService

BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PROCESS_FPS = 2
EYE_CLOSED_THRESHOLD = 0.20
YAWNING_THRESHOLD = 0.60
SUSTAINED_CLOSURE_SECONDS = 2.0


def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = (box_a["x1"], box_a["y1"], box_a["x2"], box_a["y2"])

    bx1, by1, bx2, by2 = (box_b["x1"], box_b["y1"], box_b["x2"], box_b["y2"])

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


class VideoProcessingService:

    def __init__(self):
        self.detector = FatigueDetectionService()

    def process_video(self, video_path: str):

        capture = cv2.VideoCapture(video_path)

        if not capture.isOpened():
            raise ValueError("Unable to open uploaded video")

        original_fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if original_fps <= 0:
            capture.release()
            raise ValueError("Invalid video FPS")

        duration = total_frames / original_fps

        if duration > 300:
            capture.release()
            raise ValueError("Maximum video duration is 5 minutes")

        frame_interval = max(1, round(original_fps / PROCESS_FPS))

        output_id = uuid.uuid4().hex

        output_path = OUTPUT_DIR / f"{output_id}.mp4"

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Ensure MP4 dimensions are even (required by many video codecs)
        output_width = width - (width % 2)
        output_height = height - (height % 2)

        if output_width <= 0 or output_height <= 0:
            capture.release()
            raise ValueError("Invalid video dimensions")

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            PROCESS_FPS,
            (output_width, output_height),
        )

        if not writer.isOpened():
            capture.release()
            raise ValueError("Unable to initialize MP4 video writer")

        if not writer.isOpened():
            capture.release()
            raise ValueError("Unable to create output video")

        tracks = {}
        next_track_id = 1
        frame_results = []
        total_face_observations = 0
        total_person_observations = 0
        frame_index = 0

        try:
            while True:

                success, frame = capture.read()

                if not success:
                    break

                current_frame = frame_index
                frame_index += 1

                # Process only selected frames
                if current_frame % frame_interval != 0:
                    continue

                timestamp = current_frame / original_fps

                result = self.detector.detect(frame)

                faces = result["faces"]

                total_face_observations += len(faces)
                total_person_observations += result["person_count"]

                used_track_ids = set()

                for face in faces:

                    bbox = face["bounding_box"]

                    # Match current face with previous face tracks
                    best_track_id = None
                    best_iou = 0.0

                    for track_id, track in tracks.items():

                        if track_id in used_track_ids:
                            continue

                        overlap = calculate_iou(bbox, track["last_bbox"])

                        if overlap > best_iou:
                            best_iou = overlap
                            best_track_id = track_id

                    if best_iou < 0.20:
                        best_track_id = next_track_id
                        next_track_id += 1

                        tracks[best_track_id] = {
                            "last_bbox": bbox,
                            "observations": [],
                            "eye_closed_start": None,
                            "max_eye_closure_seconds": 0.0,
                            "events": [],
                        }

                    track = tracks[best_track_id]

                    used_track_ids.add(best_track_id)
                    track["last_bbox"] = bbox

                    metrics = face["metrics"]

                    ear = metrics["average_ear"]
                    mar = metrics["mouth_mar"]

                    eye_closed = ear < EYE_CLOSED_THRESHOLD
                    possible_yawn = mar > YAWNING_THRESHOLD

                    if eye_closed:

                        if track["eye_closed_start"] is None:
                            track["eye_closed_start"] = timestamp

                    else:

                        if track["eye_closed_start"] is not None:

                            closure_duration = timestamp - track["eye_closed_start"]

                            track["max_eye_closure_seconds"] = max(
                                track["max_eye_closure_seconds"], closure_duration
                            )

                            if closure_duration >= SUSTAINED_CLOSURE_SECONDS:
                                track["events"].append(
                                    {
                                        "type": "SUSTAINED_EYE_CLOSURE",
                                        "start": track["eye_closed_start"],
                                        "end": timestamp,
                                        "duration_seconds": round(closure_duration, 2),
                                    }
                                )

                            track["eye_closed_start"] = None

                    track["observations"].append(
                        {
                            "timestamp": round(timestamp, 3),
                            "ear": round(ear, 4),
                            "mar": round(mar, 4),
                            "eye_closed": eye_closed,
                            "possible_yawn": possible_yawn,
                        }
                    )

                    # Draw stable track ID
                    x1 = bbox["x1"]
                    y1 = bbox["y1"]

                    cv2.putText(
                        result["annotated_image"],
                        f"Track {best_track_id}",
                        (x1, max(20, y1 - 55)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2,
                    )

                annotated = result["annotated_image"]

                if annotated is None:
                    raise ValueError("Frame annotation returned an empty image")

                # Ensure output frames have the correct dimensions
                if annotated.shape[:2] != (output_height, output_width):
                    annotated = cv2.resize(
                        annotated,
                        (output_width, output_height),
                        interpolation=cv2.INTER_AREA,
                    )

                # Ensure the frame is a valid 3-channel image
                if annotated.ndim != 3 or annotated.shape[2] != 3:
                    raise ValueError("Invalid annotated frame format")

                writer.write(annotated)

                frame_results.append(
                    {
                        "frame": current_frame,
                        "timestamp": round(timestamp, 3),
                        "face_count": len(faces),
                        "person_count": result["person_count"],
                    }
                )

            # Close any eye-closure interval still active at video end
            for track_id, track in tracks.items():

                if track["eye_closed_start"] is not None:

                    closure_duration = duration - track["eye_closed_start"]

                    track["max_eye_closure_seconds"] = max(
                        track["max_eye_closure_seconds"], closure_duration
                    )

                    if closure_duration >= SUSTAINED_CLOSURE_SECONDS:
                        track["events"].append(
                            {
                                "type": "SUSTAINED_EYE_CLOSURE",
                                "start": track["eye_closed_start"],
                                "end": duration,
                                "duration_seconds": round(closure_duration, 2),
                            }
                        )

        finally:
            capture.release()
            writer.release()

        face_reports = []

        for track_id, track in tracks.items():

            observations = track["observations"]

            face_reports.append(
                {
                    "track_id": track_id,
                    "observation_count": len(observations),
                    "max_eye_closure_seconds": round(
                        track["max_eye_closure_seconds"], 2
                    ),
                    "events": track["events"],
                    "observations": observations,
                }
            )

        return {
            "video": {
                "output_file": output_path.name,
                "duration_seconds": round(duration, 2),
                "original_fps": round(original_fps, 2),
                "processing_fps": PROCESS_FPS,
                "total_source_frames": total_frames,
                "processed_frames": len(frame_results),
            },
            "summary": {
                "unique_face_tracks": len(tracks),
                "total_face_observations": total_face_observations,
                "total_person_observations": total_person_observations,
            },
            "faces": face_reports,
            "frames": frame_results,
        }

    def close(self):
        self.detector.close()
