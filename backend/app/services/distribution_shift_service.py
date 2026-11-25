import json
from pathlib import Path

import cv2
import numpy as np

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[3]

REFERENCE_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "evaluation"
    / "image_condition_reference.json"
)


def load_reference():
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(
            f"Image condition reference not found: {REFERENCE_PATH}"
        )

    with REFERENCE_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def detect_distribution_shift(image: Image.Image):
    reference = load_reference()

    image = image.convert("RGB")
    image_array = np.array(image)

    gray = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2GRAY,
    )

    current_metrics = {
        "brightness": float(np.mean(gray)),
        "contrast": float(np.std(gray)),
        "blur_score": float(
            cv2.Laplacian(gray, cv2.CV_64F).var()
        ),
    }

    shifted_metrics = []

    for metric_name, value in current_metrics.items():
        limits = reference["metrics"][metric_name]

        lower = limits["q01"]
        upper = limits["q99"]

        if value < lower or value > upper:
            shifted_metrics.append(metric_name)

    return {
        "is_shift_detected": len(shifted_metrics) > 0,
        "shifted_metrics": shifted_metrics,
        "current_metrics": {
            key: round(value, 4)
            for key, value in current_metrics.items()
        },
        "reference_category": reference["category"],
        "reference_images": reference["training_images"],
        "shift_method": "image_condition_percentile_check",
        "shift_scope": "brightness_contrast_blur",
    }
