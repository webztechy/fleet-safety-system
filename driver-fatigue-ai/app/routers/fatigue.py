import base64
import cv2
import numpy as np

from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.fatigue_service import FatigueDetectionService

router = APIRouter(prefix="/api/fatigue", tags=["Driver Fatigue Detection"])

detector = FatigueDetectionService()

MAX_FILE_SIZE = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000


@router.post("/detect")
async def detect_fatigue(file: UploadFile = File(...)):

    if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(
            status_code=400, detail="Only JPEG, PNG and WebP images are supported."
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Image must not exceed 5 MB.")

    image_array = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400, detail="Invalid image or unsupported image format."
        )

    height, width = image.shape[:2]

    if height * width > MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=413, detail="Image dimensions are too large.")

    try:
        result = detector.detect(image)

        # Encode annotated image as JPEG
        success, encoded_image = cv2.imencode(".jpg", result["annotated_image"])

        if not success:
            raise HTTPException(
                status_code=500, detail="Could not encode annotated image."
            )

        image_base64 = base64.b64encode(encoded_image.tobytes()).decode("utf-8")

        return {
            "success": True,
            "message": "Image detection completed",
            "summary": {
                "face_count": result["face_count"],
                "person_count": result["person_count"],
            },
            "faces": result["faces"],
            "persons": result["persons"],
            "annotated_image": (f"data:image/jpeg;base64,{image_base64}"),
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(status_code=500, detail="Image detection failed.")

    finally:
        await file.close()
