import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "evaluation"
EXISTING_CALIBRATOR_PATH = OUTPUT_DIR / "confidence_calibrator.joblib"
CANDIDATE_CALIBRATOR_PATH = (
    OUTPUT_DIR / "confidence_calibrator_candidate.joblib"
)
REPORT_PATH = OUTPUT_DIR / "confidence_calibration_report.json"
MIN_CALIBRATION_SAMPLES = 100
MIN_SAMPLES_PER_CLASS = 20
CV_FOLDS = 5


def validate_calibration_data(
    scores,
    labels,
    minimum_samples=MIN_CALIBRATION_SAMPLES,
    minimum_per_class=MIN_SAMPLES_PER_CLASS,
):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)

    if scores.ndim != 1 or labels.ndim != 1 or scores.size != labels.size:
        raise ValueError("Scores and labels must be matching one-dimensional arrays.")
    if scores.size < minimum_samples:
        raise ValueError(
            f"At least {minimum_samples} calibration samples are required; "
            f"received {scores.size}."
        )
    if not np.isfinite(scores).all():
        raise ValueError("Calibration scores must all be finite.")
    if np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError("Calibration anomaly scores must be within [0, 1].")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Calibration labels must contain only 0 and 1.")

    labels = labels.astype(np.int64)
    counts = np.bincount(labels, minlength=2)
    if np.any(counts < minimum_per_class):
        raise ValueError(
            "Calibration data must contain at least "
            f"{minimum_per_class} samples from each class; "
            f"received normal={counts[0]}, anomaly={counts[1]}."
        )

    return scores, labels


def _new_calibrator(method):
    if method == "platt":
        return LogisticRegression(
            C=1.0,
            solver="lbfgs",
            random_state=42,
        )
    if method == "isotonic":
        return IsotonicRegression(
            out_of_bounds="clip",
            y_min=0.0,
            y_max=1.0,
        )
    raise ValueError(f"Unsupported calibration method: {method}")


def _fit(calibrator, method, scores, labels):
    if method == "platt":
        calibrator.fit(scores.reshape(-1, 1), labels)
    else:
        calibrator.fit(scores, labels)
    return calibrator


def fit_calibrator(scores, labels, method):
    scores, labels = validate_calibration_data(scores, labels)
    return _fit(_new_calibrator(method), method, scores, labels)


def _predict_probabilities(calibrator, scores):
    scores = np.asarray(scores, dtype=np.float64)
    if hasattr(calibrator, "predict_proba"):
        classes = np.asarray(getattr(calibrator, "classes_", []))
        positive_class = np.flatnonzero(classes == 1)
        if positive_class.size != 1:
            raise ValueError("Classifier calibrator does not expose class 1.")
        probabilities = calibrator.predict_proba(scores.reshape(-1, 1))
        return np.asarray(probabilities, dtype=np.float64)[:, positive_class[0]]
    return np.asarray(calibrator.predict(scores), dtype=np.float64).reshape(-1)


def cross_validated_brier(scores, labels, method):
    scores, labels = validate_calibration_data(scores, labels)
    splitter = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=42,
    )
    fold_scores = []

    for training_indices, test_indices in splitter.split(
        scores.reshape(-1, 1),
        labels,
    ):
        calibrator = _fit(
            _new_calibrator(method),
            method,
            scores[training_indices],
            labels[training_indices],
        )
        probabilities = _predict_probabilities(
            calibrator,
            scores[test_indices],
        )
        fold_scores.append(
            float(brier_score_loss(labels[test_indices], probabilities))
        )

    return {
        "folds": fold_scores,
        "mean_brier_score": float(np.mean(fold_scores)),
    }


def expected_calibration_error(y_true, probabilities, bins=10):
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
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
            ece += float(selected.mean()) * abs(
                float(y_true[selected].mean() - probabilities[selected].mean())
            )

    return float(ece)


def reliability_bins(y_true, probabilities, bins=5):
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    groups = np.array_split(np.argsort(probabilities, kind="stable"), bins)
    result = []

    for index, selected in enumerate(groups, start=1):
        if selected.size == 0:
            continue
        result.append({
            "bin": index,
            "count": int(selected.size),
            "mean_probability": float(probabilities[selected].mean()),
            "observed_anomaly_rate": float(y_true[selected].mean()),
        })

    return result


def calculate_metrics(y_true, probabilities, checkpoint_labels=None):
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predicted = (probabilities >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predicted,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "sample_count": int(len(y_true)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "ece_10_equal_width": expected_calibration_error(
            y_true,
            probabilities,
            bins=10,
        ),
        "ece_5_equal_count": float(sum(
            item["count"] / len(y_true)
            * abs(item["observed_anomaly_rate"] - item["mean_probability"])
            for item in reliability_bins(y_true, probabilities, bins=5)
        )),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc_average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "probability_threshold_0_5": {
            "precision": float(precision_score(
                y_true,
                predicted,
                zero_division=0,
            )),
            "recall": float(recall_score(
                y_true,
                predicted,
                zero_division=0,
            )),
            "f1": float(f1_score(
                y_true,
                predicted,
                zero_division=0,
            )),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
        "reliability_bins_5_equal_count": reliability_bins(
            y_true,
            probabilities,
            bins=5,
        ),
    }

    if checkpoint_labels is not None:
        checkpoint_labels = np.asarray(checkpoint_labels, dtype=np.int64)
        metrics["disagreements_with_checkpoint_label_at_probability_0_5"] = int(
            np.sum(predicted != checkpoint_labels)
        )

    return metrics


def _stratified_brier_difference_interval(
    y_true,
    candidate_probabilities,
    existing_probabilities,
    bootstrap_samples=2000,
):
    y_true = np.asarray(y_true, dtype=np.int64)
    candidate_probabilities = np.asarray(candidate_probabilities, dtype=np.float64)
    existing_probabilities = np.asarray(existing_probabilities, dtype=np.float64)
    groups = [np.flatnonzero(y_true == label) for label in (0, 1)]
    random = np.random.default_rng(42)
    differences = np.empty(bootstrap_samples, dtype=np.float64)

    for index in range(bootstrap_samples):
        selected = np.concatenate([
            random.choice(group, size=group.size, replace=True)
            for group in groups
        ])
        differences[index] = (
            brier_score_loss(y_true[selected], candidate_probabilities[selected])
            - brier_score_loss(y_true[selected], existing_probabilities[selected])
        )

    lower, median, upper = np.quantile(differences, [0.025, 0.5, 0.975])
    return {
        "candidate_minus_existing_brier_95_percent_interval": [
            float(lower),
            float(upper),
        ],
        "median_difference": float(median),
        "bootstrap_samples": bootstrap_samples,
        "sampling": "stratified by actual class",
    }


def _load_partitions(data_path):
    frame = pd.read_csv(data_path)
    required = {"split", "actual_label", "anomaly_score"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Calibration CSV is missing columns: {sorted(missing)}")

    calibration = frame[frame["split"] == "calibration"].copy()
    validation = frame[frame["split"] == "validation"].copy()
    if calibration.empty or validation.empty:
        raise ValueError("Both calibration and validation partitions are required.")

    if "sample_id" in frame.columns:
        identity_columns = ["sample_id"]
    elif {"category", "filename"}.issubset(frame.columns):
        identity_columns = ["category", "filename"]
    else:
        raise ValueError(
            "Calibration CSV must identify rows with sample_id or "
            "category and filename columns."
        )

    if frame[identity_columns].isna().any().any():
        raise ValueError("Calibration sample identifiers cannot be empty.")
    if frame.duplicated(identity_columns).any():
        raise ValueError("Calibration CSV contains duplicate sample identifiers.")

    calibration_ids = set(
        map(tuple, calibration[identity_columns].to_numpy())
    )
    validation_ids = set(
        map(tuple, validation[identity_columns].to_numpy())
    )
    if calibration_ids.intersection(validation_ids):
        raise ValueError("Calibration and validation samples overlap.")

    calibration_scores, calibration_labels = validate_calibration_data(
        calibration["anomaly_score"].to_numpy(),
        calibration["actual_label"].to_numpy(),
    )
    validation_scores, validation_labels = validate_calibration_data(
        validation["anomaly_score"].to_numpy(),
        validation["actual_label"].to_numpy(),
        minimum_samples=2,
        minimum_per_class=1,
    )

    return (
        calibration,
        validation,
        calibration_scores,
        calibration_labels,
        validation_scores,
        validation_labels,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Fit and independently evaluate a probability calibrator."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=(
            Path(os.environ["PROMETHEUS_CALIBRATION_CSV"])
            if os.environ.get("PROMETHEUS_CALIBRATION_CSV")
            else None
        ),
        help=(
            "Labeled CSV with disjoint calibration/validation rows. "
            "May also be set with PROMETHEUS_CALIBRATION_CSV."
        ),
    )
    parser.add_argument(
        "--baseline-calibrator",
        type=Path,
        default=None,
        help=(
            "Optional existing calibrator for validation comparison. "
            "If omitted, the standard local baseline is used when present."
        ),
    )
    args = parser.parse_args(argv)

    if args.input is None:
        parser.error(
            "provide --input or set PROMETHEUS_CALIBRATION_CSV; see README.md "
            "for generating the labeled CSV from MVTec AD screw data"
        )
    if not args.input.is_file():
        raise FileNotFoundError(
            f"Calibration dataset not found: {args.input}. "
            "Provide a labeled CSV using --input or "
            "PROMETHEUS_CALIBRATION_CSV."
        )

    baseline_path = args.baseline_calibrator
    if baseline_path is None and EXISTING_CALIBRATOR_PATH.is_file():
        baseline_path = EXISTING_CALIBRATOR_PATH
    if baseline_path is not None and not baseline_path.is_file():
        raise FileNotFoundError(
            f"Requested baseline calibrator not found: {baseline_path}"
        )
    if CANDIDATE_CALIBRATOR_PATH.exists() or REPORT_PATH.exists():
        raise FileExistsError(
            "Candidate calibrator or report already exists; refusing to overwrite."
        )

    (
        calibration,
        validation,
        calibration_scores,
        calibration_labels,
        validation_scores,
        validation_labels,
    ) = _load_partitions(args.input)

    cv_scores = {
        method: cross_validated_brier(
            calibration_scores,
            calibration_labels,
            method,
        )
        for method in ("platt", "isotonic")
    }
    selected_method = min(
        cv_scores,
        key=lambda method: cv_scores[method]["mean_brier_score"],
    )
    candidate = fit_calibrator(
        calibration_scores,
        calibration_labels,
        selected_method,
    )

    existing_probabilities = None
    if baseline_path is not None:
        existing = joblib.load(baseline_path)
        existing_probabilities = _predict_probabilities(
            existing,
            validation_scores,
        )
    candidate_probabilities = _predict_probabilities(
        candidate,
        validation_scores,
    )
    checkpoint_labels = (
        validation["model_predicted_label"].to_numpy(dtype=np.int64)
        if "model_predicted_label" in validation.columns
        else None
    )

    report = {
        "selected_method": selected_method,
        "selection_rule": (
            "Lower mean Brier score in 5-fold stratified cross-validation "
            "using calibration rows only."
        ),
        "cross_validation": cv_scores,
        "training_data": str(args.input),
        "calibration_samples": int(len(calibration)),
        "calibration_class_counts": {
            "normal": int(np.sum(calibration_labels == 0)),
            "anomaly": int(np.sum(calibration_labels == 1)),
        },
        "validation_samples": int(len(validation)),
        "calibration_score_range": [
            float(calibration_scores.min()),
            float(calibration_scores.max()),
        ],
        "validation_metrics": {
            "existing": (
                calculate_metrics(
                    validation_labels,
                    existing_probabilities,
                    checkpoint_labels,
                )
                if existing_probabilities is not None
                else None
            ),
            "candidate": calculate_metrics(
                validation_labels,
                candidate_probabilities,
                checkpoint_labels,
            ),
        },
        "brier_comparison_uncertainty": (
            _stratified_brier_difference_interval(
                validation_labels,
                candidate_probabilities,
                existing_probabilities,
            )
            if existing_probabilities is not None
            else None
        ),
        "baseline_calibrator": (
            str(baseline_path) if baseline_path is not None else None
        ),
        "baseline_comparison_note": (
            "Baseline comparison omitted because no baseline calibrator "
            "was supplied or found."
            if baseline_path is None
            else (
                "The baseline artifact's fitting dataset/report were not "
                "present for provenance verification."
            )
        ),
        "interpretation": (
            "Development-set probability estimate only. The validation "
            "partition is small and not independent factory validation. "
            "Isotonic regression can return endpoint probabilities and "
            "clips scores outside its observed calibration range."
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(candidate, CANDIDATE_CALIBRATOR_PATH)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    if baseline_path is None:
        print(
            "Baseline comparison skipped: no baseline calibrator supplied "
            "or found."
        )
    print(f"Saved candidate calibrator: {CANDIDATE_CALIBRATOR_PATH}")
    print(f"Saved validation report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
