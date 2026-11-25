import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "datasets" / "MVTecAD" / "screw" / "train" / "good"
OUTPUT_PATH = ROOT / "outputs" / "evaluation" / "image_condition_reference.json"


def calculate_metrics(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    return {
        "brightness": float(np.mean(image)),
        "contrast": float(np.std(image)),
        "blur_score": float(cv2.Laplacian(image, cv2.CV_64F).var()),
    }


image_paths = sorted(IMAGE_DIR.glob("*.png"))

if not image_paths:
    raise FileNotFoundError(f"No training images found in {IMAGE_DIR}")

metrics = {
    "brightness": [],
    "contrast": [],
    "blur_score": [],
}

for image_path in image_paths:
    result = calculate_metrics(image_path)

    for key, value in result.items():
        metrics[key].append(value)


reference = {
    "method": "Normal training image condition reference",
    "category": "screw",
    "training_images": len(image_paths),
    "metrics": {},
    "threshold_method": "1st and 99th percentile of normal training images",
}

for key, values in metrics.items():
    reference["metrics"][key] = {
        "median": float(np.median(values)),
        "q01": float(np.percentile(values, 1)),
        "q99": float(np.percentile(values, 99)),
    }

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.write_text(json.dumps(reference, indent=4))

print("\nIMAGE CONDITION REFERENCE CREATED")
print("---------------------------------")
print(json.dumps(reference, indent=4))
print(f"\nSaved to: {OUTPUT_PATH}")
