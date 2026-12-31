from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Optional

app = FastAPI(title="AI Fleet Safety API")


class VehicleTelemetry(BaseModel):
    vehicle_id: str
    driver_id: str

    speed: float
    latitude: float
    longitude: float

    harsh_braking: bool = False
    harsh_acceleration: bool = False
    phone_detected: bool = False

    # Probability supplied by an edge AI camera model
    fatigue_probability: float = Field(default=0, ge=0, le=1)


def calculate_driver_risk(data: VehicleTelemetry):

    risk_score = 0
    alerts = []

    # Speed monitoring
    if data.speed > 100:
        risk_score += 30
        alerts.append("High speed detected")

    elif data.speed > 80:
        risk_score += 15
        alerts.append("Speed warning")

    # Harsh braking
    if data.harsh_braking:
        risk_score += 15
        alerts.append("Harsh braking detected")

    # Harsh acceleration
    if data.harsh_acceleration:
        risk_score += 10
        alerts.append("Harsh acceleration detected")

    # Driver distraction
    if data.phone_detected:
        risk_score += 25
        alerts.append("Phone usage detected")

    # AI fatigue probability
    if data.fatigue_probability >= 0.8:
        risk_score += 30
        alerts.append("Possible driver fatigue")

    elif data.fatigue_probability >= 0.5:
        risk_score += 15
        alerts.append("Fatigue warning")

    risk_score = min(risk_score, 100)

    if risk_score >= 60:
        risk_level = "HIGH"

    elif risk_score >= 30:
        risk_level = "MEDIUM"

    else:
        risk_level = "LOW"

    return {
        "vehicle_id": data.vehicle_id,
        "driver_id": data.driver_id,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "alerts": alerts,
    }


@app.post("/api/fleet/telemetry")
async def receive_telemetry(data: VehicleTelemetry):

    result = calculate_driver_risk(data)

    return {"success": True, "message": "Telemetry processed", "data": result}


@app.get("/api/fleet/health")
async def health():
    return {"status": "running"}
