
import numpy as np


def estimate_severity(anomaly_map, predicted_mask):
    """
    Estimate defect severity from anomaly intensity and affected area.

    This is a heuristic estimate, not verified physical damage.
    """

    anomaly_map = np.asarray(anomaly_map, dtype=np.float32)
    predicted_mask = np.asarray(predicted_mask) > 0

    if anomaly_map.shape != predicted_mask.shape:
        raise ValueError("Anomaly map and predicted mask must have the same shape.")

    if anomaly_map.size == 0:
        raise ValueError("Empty anomaly map.")

    anomaly_map = np.nan_to_num(
        anomaly_map,
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )

    anomaly_map = np.clip(anomaly_map, 0.0, 1.0)

    affected_area = float(predicted_mask.mean() * 100)

    if np.any(predicted_mask):
        intensity = float(anomaly_map[predicted_mask].mean())
        peak_intensity = float(anomaly_map[predicted_mask].max())
    else:
        intensity = 0.0
        peak_intensity = 0.0

    # Transparent heuristic combining area and intensity.
    severity_index = (
        0.60 * intensity +
        0.40 * min(affected_area / 10.0, 1.0)
    )

    if not np.any(predicted_mask):
        level = "none"
    elif severity_index < 0.30:
        level = "low"
    elif severity_index < 0.60:
        level = "medium"
    else:
        level = "high"

    return {
        "severity_level": level,
        "severity_index": round(float(severity_index), 4),
        "affected_area_percent": round(affected_area, 2),
        "mean_anomaly_intensity": round(intensity, 4),
        "peak_anomaly_intensity": round(peak_intensity, 4),
        "severity_method": "heuristic_area_intensity",
        "severity_is_estimate": True,
    }
