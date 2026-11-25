
REVIEW_THRESHOLD = 0.5816643238067627

# Predictions within this distance of the threshold
# should receive additional human review.
REVIEW_MARGIN = 0.05


def classify_inspection(anomaly_score, distribution_shift):
    score = float(anomaly_score)

    distance_from_threshold = abs(
        score - REVIEW_THRESHOLD
    )

    shift_detected = distribution_shift.get(
        "is_shift_detected", False
    )

    if shift_detected:
        status = "review_required"
        reason = "Distribution shift detected"

    elif distance_from_threshold <= REVIEW_MARGIN:
        status = "review_required"
        reason = "Anomaly score is close to decision threshold"

    elif score > REVIEW_THRESHOLD:
        status = "anomaly"
        reason = "Anomaly score exceeds calibrated threshold"

    else:
        status = "normal"
        reason = "Anomaly score is below calibrated threshold"

    return {
        "inspection_status": status,
        "review_recommended": status == "review_required",
        "review_reason": reason,
        "decision_threshold": REVIEW_THRESHOLD,
        "review_margin": REVIEW_MARGIN,
        "distance_from_threshold": round(
            distance_from_threshold, 4
        ),
        "decision_method": "threshold_with_human_review"
    }
