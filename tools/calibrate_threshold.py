
from pathlib import Path
import json

import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "evaluation" / "baseline_development.csv"
OUTPUT = ROOT / "outputs" / "evaluation"

MIN_RECALL = 0.95


def calculate_metrics(actual, predicted):
    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    return {
        "precision": float(
            precision_score(actual, predicted, zero_division=0)
        ),
        "recall": float(
            recall_score(actual, predicted, zero_division=0)
        ),
        "f1": float(
            f1_score(actual, predicted, zero_division=0)
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def main():
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    df = pd.read_csv(INPUT)

    calibration = df[df["split"] == "calibration"].copy()
    validation = df[df["split"] == "validation"].copy()

    if calibration.empty or validation.empty:
        raise ValueError("Calibration or validation data is empty.")

    y_cal = calibration["actual_label"].astype(int).to_numpy()
    s_cal = calibration["anomaly_score"].astype(float).to_numpy()

    y_val = validation["actual_label"].astype(int).to_numpy()
    s_val = validation["anomaly_score"].astype(float).to_numpy()

    # Candidate thresholds come only from calibration scores.
    candidates = sorted(set(s_cal.tolist()))

    best = None

    for threshold in candidates:
        predicted = (s_cal >= threshold).astype(int)

        metrics = calculate_metrics(y_cal, predicted)

        if metrics["recall"] < MIN_RECALL:
            continue

        candidate = {
            "threshold": float(threshold),
            **metrics,
        }

        # Prefer higher F1; break ties using higher precision.
        if (
            best is None
            or candidate["f1"] > best["f1"]
            or (
                candidate["f1"] == best["f1"]
                and candidate["precision"] > best["precision"]
            )
        ):
            best = candidate

    if best is None:
        raise RuntimeError(
            "No threshold achieved the required recall. "
            "Review calibration scores and MIN_RECALL."
        )

    threshold = best["threshold"]

    # Evaluate exactly once on the independent validation split.
    val_predictions = (s_val >= threshold).astype(int)

    validation_metrics = calculate_metrics(
        y_val, val_predictions
    )

    result = {
        "method": "Calibration-only threshold selection",
        "calibration_images": int(len(calibration)),
        "validation_images": int(len(validation)),
        "minimum_calibration_recall": MIN_RECALL,
        "selected_anomaly_threshold": threshold,
        "calibration_metrics": best,
        "validation_metrics": validation_metrics,
        "validation_image_auroc": float(
            roc_auc_score(y_val, s_val)
        ),
        "warning": (
            "Threshold performance on this small validation set "
            "is an estimate, not a guaranteed production result. "
            "The threshold is not a probability or confidence score."
        ),
    }

    output_path = OUTPUT / "threshold_calibration.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    print("\n========== THRESHOLD CALIBRATION ==========")
    print(json.dumps(result, indent=4))
    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
