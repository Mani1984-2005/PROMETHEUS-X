from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CALIBRATOR_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "evaluation"
    / "confidence_calibrator_candidate.joblib"
)


class ConfidenceCalibratorUnavailableError(FileNotFoundError):
    pass


@lru_cache(maxsize=1)
def load_calibrator():
    if not CALIBRATOR_PATH.exists():
        raise ConfidenceCalibratorUnavailableError(
            f"Confidence calibrator not found: {CALIBRATOR_PATH}. "
            "Generate it by following the calibration instructions in "
            "README.md, or provision a reviewed candidate at this path. "
            "The inspection service does not fall back to uncalibrated "
            "probabilities."
        )

    return joblib.load(CALIBRATOR_PATH)


def estimate_anomaly_probability(anomaly_score):
    try:
        score = float(anomaly_score)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError("Anomaly score must be a finite number.") from error

    if not np.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("Anomaly score must be finite and within [0, 1].")

    calibrator = load_calibrator()

    if hasattr(calibrator, "predict_proba"):
        classes = np.asarray(getattr(calibrator, "classes_", []))
        positive_class = np.flatnonzero(classes == 1)
        if positive_class.size != 1:
            raise ValueError(
                "Probability calibrator must expose exactly one positive class."
            )

        probabilities = np.asarray(
            calibrator.predict_proba(np.array([[score]], dtype=np.float64)),
            dtype=np.float64,
        )
        if (
            probabilities.ndim != 2
            or probabilities.shape[0] != 1
            or probabilities.shape[1] != classes.size
        ):
            raise ValueError("Probability calibrator returned an invalid shape.")
        probability = probabilities[0, positive_class[0]]
    elif hasattr(calibrator, "predict"):
        predictions = np.asarray(
            calibrator.predict(np.array([score], dtype=np.float64)),
            dtype=np.float64,
        )
        if predictions.size != 1:
            raise ValueError("Probability calibrator returned an invalid shape.")
        probability = predictions.reshape(-1)[0]
    else:
        raise TypeError(
            "Probability calibrator must implement predict_proba or predict."
        )

    probability = float(probability)
    if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(
            "Probability calibrator returned a value outside [0, 1]."
        )

    return round(probability, 4)
