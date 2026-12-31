import os
import tempfile
import logging

from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException
from starlette.concurrency import run_in_threadpool

from app.services.video_service import VideoProcessingService

router = APIRouter(prefix="/api/video", tags=["Video Fatigue Detection"])

video_service = VideoProcessingService()
logger = logging.getLogger(__name__)

MAX_VIDEO_SIZE = 100 * 1024 * 1024

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


@router.post("/analyze")
async def analyze_video(file: UploadFile = File(...)):

    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format")

    temp_path = None

    try:
        contents = await file.read(MAX_VIDEO_SIZE + 1)

        if len(contents) > MAX_VIDEO_SIZE:
            raise HTTPException(status_code=413, detail="Video must not exceed 100 MB")

        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded video is empty")

        with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as temp_file:

            temp_file.write(contents)
            temp_path = temp_file.name

        res = video_service.process_video(temp_path)
        return res

        # result = await run_in_threadpool(video_service.process_video, temp_path)

        # result["video"]["video_url"] = f"/output/{result['video']['output_file']}"

        # return {"success": True, "message": "Video analysis completed", "data": result}

        # return {"success": True, "message": "Video analysis completed"}

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        raise HTTPException(status_code=500, detail="Video processing failed")

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()
