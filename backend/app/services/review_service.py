
REVIEW_REFERENCE_THRESHOLD = 0.5816643238067627

# Predictions within this distance of the threshold
# should receive additional human review.
REVIEW_MARGIN = 0.05


def classify_inspection(
    anomaly_score,
    distribution_shift,
    model_is_anomaly,
    anomaly_probability=None,
):
    """Keep the checkpoint class and review disagreements or uncertain cases."""
    score = float(anomaly_score)
    probability_disagrees = False

    if anomaly_probability is not None:
        probability = float(anomaly_probability)
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Anomaly probability must be within [0, 1].")
        probability_disagrees = (probability >= 0.5) != bool(model_is_anomaly)

    distance_from_threshold = abs(
        score - REVIEW_REFERENCE_THRESHOLD
    )

    shift_detected = distribution_shift.get(
        "is_shift_detected", False
    )

    if shift_detected:
        status = "review_required"
        reason = "Distribution shift detected"

    elif distance_from_threshold <= REVIEW_MARGIN:
        status = "review_required"
        reason = "Anomaly score is within the review threshold band"

    elif probability_disagrees:
        status = "review_required"
        reason = "Calibrated probability disagrees with the checkpoint class"

    else:
        status = "anomaly" if model_is_anomaly else "normal"
        reason = (
            "PatchCore checkpoint classified the image as anomalous"
            if model_is_anomaly
            else "PatchCore checkpoint classified the image as normal"
        )

    return {
        "inspection_status": status,
        "review_recommended": status == "review_required",
        "review_reason": reason,
        "decision_threshold": REVIEW_REFERENCE_THRESHOLD,
        "decision_threshold_role": "review_reference_only",
        "review_margin": REVIEW_MARGIN,
        "distance_from_threshold": round(
            distance_from_threshold, 4
        ),
        "decision_method": "checkpoint_label_with_review_guard"
    }
