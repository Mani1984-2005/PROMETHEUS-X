import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "outputs" / "evaluation" / "baseline_development.csv"
OUTPUT_DIR = ROOT / "outputs" / "evaluation"

df = pd.read_csv(DATA_PATH)

calibration = df[df["split"] == "calibration"].copy()
validation = df[df["split"] == "validation"].copy()

X_cal = calibration[["anomaly_score"]].to_numpy()
y_cal = calibration["actual_label"].to_numpy()

X_val = validation[["anomaly_score"]].to_numpy()
y_val = validation["actual_label"].to_numpy()

if len(np.unique(y_cal)) != 2:
    raise ValueError("Calibration data must contain both normal and anomalous samples.")

if len(np.unique(y_val)) != 2:
    raise ValueError("Validation data must contain both classes.")

# Fit Platt scaling using calibration data only.
calibrator = LogisticRegression(
    C=1.0,
    solver="lbfgs",
    random_state=42,
)
calibrator.fit(X_cal, y_cal)

cal_prob = calibrator.predict_proba(X_cal)[:, 1]
val_prob = calibrator.predict_proba(X_val)[:, 1]


def expected_calibration_error(y_true, probabilities, bins=10):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0

    for index in range(bins):
        if index == bins - 1:
            selected = (
                (probabilities >= edges[index])
                & (probabilities <= edges[index + 1])
            )
        else:
            selected = (
                (probabilities >= edges[index])
                & (probabilities < edges[index + 1])
            )

        if np.any(selected):
            accuracy = y_true[selected].mean()
            confidence = probabilities[selected].mean()
            ece += selected.mean() * abs(accuracy - confidence)

    return float(ece)


def calculate_metrics(y_true, probabilities):
    return {
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "expected_calibration_error_10_bins": expected_calibration_error(
            y_true, probabilities
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "sample_count": int(len(y_true)),
    }


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model_path = OUTPUT_DIR / "confidence_calibrator.joblib"
report_path = OUTPUT_DIR / "confidence_calibration.json"

joblib.dump(calibrator, model_path)

report = {
    "method": "Platt scaling using Logistic Regression",
    "training_data": "calibration split only",
    "calibration_samples": int(len(calibration)),
    "validation_samples": int(len(validation)),
    "calibration_metrics": calculate_metrics(y_cal, cal_prob),
    "validation_metrics": calculate_metrics(y_val, val_prob),
    "model_file": str(model_path.relative_to(ROOT)),
    "interpretation": (
        "Output is a calibrated anomaly-probability estimate for this "
        "development dataset, not a guarantee of real-world probability."
    ),
}

report_path.write_text(json.dumps(report, indent=4))

print("\nCONFIDENCE CALIBRATION COMPLETE")
print("--------------------------------")
print(json.dumps(report, indent=4))
print(f"\nSaved calibrator: {model_path}")
print(f"Saved report: {report_path}")
