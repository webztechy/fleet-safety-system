from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.routers.fatigue import router as fatigue_router
from app.routers.video import router as video_router

app = FastAPI(
    title="Fleet Driver Safety AI",
    # description="Multi-face detection and driver fatigue monitoring",
    # version="1.0.0",
    description="AI-powered driver and fleet monitoring",
    version="2.0.0",
)

app.include_router(fatigue_router)
app.include_router(video_router)

app.mount("/output", StaticFiles(directory="output"), name="output")


@app.get("/")
def home():
    return {"message": "Fleet Driver Safety AI API is running"}
