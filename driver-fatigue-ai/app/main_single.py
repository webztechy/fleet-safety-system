from fastapi import FastAPI

from app.routers import fatigue

app = FastAPI(title="AI Driver Fatigue Detection API", version="1.0.0")

app.include_router(fatigue.router)


@app.get("/")
def root():
    return {"success": True, "message": "AI Fatigue Detection API is running"}
