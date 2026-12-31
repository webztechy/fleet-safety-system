def calculate_fatigue_risk(eye_ear: float, mouth_mar: float, detections: list):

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

    return {"fatigue_score": score, "fatigue_level": level}
