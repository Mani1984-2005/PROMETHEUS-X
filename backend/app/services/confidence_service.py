from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CALIBRATOR_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "evaluation"
    / "confidence_calibrator.joblib"
)


@lru_cache(maxsize=1)
def load_calibrator():
    if not CALIBRATOR_PATH.exists():
        raise FileNotFoundError(
            f"Confidence calibrator not found: {CALIBRATOR_PATH}"
        )

    return joblib.load(CALIBRATOR_PATH)


def estimate_anomaly_probability(anomaly_score):
    calibrator = load_calibrator()

    probability = calibrator.predict_proba(
        np.array([[float(anomaly_score)]])
    )[0, 1]

    return round(float(probability), 4)
