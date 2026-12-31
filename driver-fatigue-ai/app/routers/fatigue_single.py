import logging
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.fatigue_service import FatigueDetectionService
from app.services.fatigue_risk import calculate_fatigue_risk

router = APIRouter(prefix="/api/fatigue", tags=["AI Fatigue Detection"])

MAX_IMAGE_SIZE = 5 * 1024 * 1024

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}

detector = FatigueDetectionService()
logger = logging.getLogger(__name__)


@router.post("/detect")
async def detect_fatigue(file: UploadFile = File(...)):

    try:
        if file.content_type not in ALLOWED_TYPES:
            raise HTTPException(
                status_code=400, detail="Only JPEG, PNG and WebP images are supported"
            )

        image_bytes = await file.read(MAX_IMAGE_SIZE + 1)

        if not image_bytes:
            raise HTTPException(status_code=400, detail="Empty image uploaded")

        if len(image_bytes) > MAX_IMAGE_SIZE:
            raise HTTPException(status_code=413, detail="Image size exceeds 5MB")

        logger.info(
            "Processing fatigue detection: %s (%s bytes)",
            file.filename,
            len(image_bytes),
        )

        # result = detector.detect(image_bytes)

        # Run AI image detection
        result = detector.detect(image_bytes)

        if not result["face_detected"]:
            raise HTTPException(422, "Driver face could not be detected")

        metrics = result["metrics"]

        # Calculate risk
        risk = calculate_fatigue_risk(
            eye_ear=metrics["average_ear"],
            mouth_mar=metrics["mouth_mar"],
            detections=result["detections"],
        )

        result["fatigue_probability"] = risk

        # Save database event
        # event = FatigueEvent(
        #     driver_id=driver_id,
        #     vehicle_id=vehicle_id,
        #     fatigue_score=risk["fatigue_score"],
        #     fatigue_level=risk["fatigue_level"],
        #     eye_ear=metrics["average_ear"],
        #     mouth_mar=metrics["mouth_mar"],
        #     detections=result["detections"],
        #     source="IMAGE_UPLOAD"
        # )

        # db.add(event)
        # db.commit()
        # db.refresh(event)

        return {"success": True, "filename": file.filename, "data": result}

    except HTTPException:
        raise

    except ValueError as error:
        logger.exception("Invalid image or detection input")
        raise HTTPException(status_code=400, detail=str(error)) from error

    except Exception as error:
        logger.exception("Fatigue detection failed")
        raise HTTPException(
            status_code=500, detail="Fatigue detection failed"
        ) from error

    finally:
        await file.close()


""" async def detect_fatigue(file: UploadFile = File(...)):

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400, detail="Only JPEG, PNG and WebP images are supported"
        )

    image_bytes = await file.read(MAX_IMAGE_SIZE + 1)

    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image uploaded")

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(status_code=413, detail="Image size exceeds 5MB")

    try:

        result = detector.detect(image_bytes)

        return {"success": True, "filename": file.filename, "data": result}

    except ValueError as error:

        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:

        raise HTTPException(
            status_code=500, detail="Fatigue detection failed"
        ) from error

    finally:

        await file.close()
 """
