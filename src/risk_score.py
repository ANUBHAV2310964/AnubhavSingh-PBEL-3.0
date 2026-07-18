def risk_score(probability):

    score = probability * 100

    if score < 30:
        level = "LOW"

    elif score < 70:
        level = "MEDIUM"

    else:
        level = "HIGH"

    return round(score,2), level