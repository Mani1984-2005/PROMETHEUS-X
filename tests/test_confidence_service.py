import asyncio
import json
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException, UploadFile
from sklearn.isotonic import IsotonicRegression

from backend.app.api import routes
from backend.app.services import confidence_service
from backend.app.services.confidence_service import (
    ConfidenceCalibratorUnavailableError,
)
from backend.app.services.review_service import classify_inspection
from tools.calibrate_confidence import (
    _load_partitions,
    fit_calibrator,
    main as calibrate_main,
    validate_calibration_data,
)


@pytest.fixture
def isotonic_calibrator(monkeypatch):
    calibrator = IsotonicRegression(
        out_of_bounds="clip",
        y_min=0.0,
        y_max=1.0,
    ).fit(
        np.array([0.1, 0.2, 0.8, 0.9]),
        np.array([0, 0, 1, 1]),
    )
    monkeypatch.setattr(
        confidence_service,
        "load_calibrator",
        lambda: calibrator,
    )
    return calibrator


def test_isotonic_probability_handles_normal_defect_and_borderline_scores(
    isotonic_calibrator,
):
    normal_probability = confidence_service.estimate_anomaly_probability(0.2)
    borderline_probability = confidence_service.estimate_anomaly_probability(0.5)
    defect_probability = confidence_service.estimate_anomaly_probability(0.8)

    assert normal_probability == 0.0
    assert borderline_probability == pytest.approx(0.5)
    assert defect_probability == 1.0
    assert all(
        0.0 <= probability <= 1.0
        for probability in (
            normal_probability,
            borderline_probability,
            defect_probability,
        )
    )


@pytest.mark.parametrize(
    "score",
    [None, "invalid", np.nan, np.inf, -0.01, 1.01],
)
def test_invalid_or_out_of_range_anomaly_scores_are_rejected(
    isotonic_calibrator,
    score,
):
    with pytest.raises(ValueError):
        confidence_service.estimate_anomaly_probability(score)


def test_missing_calibrator_error_explains_how_to_provision(monkeypatch, tmp_path):
    missing_path = tmp_path / "confidence_calibrator_candidate.joblib"
    monkeypatch.setattr(confidence_service, "CALIBRATOR_PATH", missing_path)
    confidence_service.load_calibrator.cache_clear()

    try:
        with pytest.raises(ConfidenceCalibratorUnavailableError) as error:
            confidence_service.load_calibrator()
    finally:
        confidence_service.load_calibrator.cache_clear()

    message = str(error.value)
    assert str(missing_path) in message
    assert "README.md" in message
    assert "does not fall back" in message


def test_missing_calibrator_is_actionable_http_503(monkeypatch, tmp_path):
    class FakeImage:
        format = "PNG"
        width = 8
        height = 8

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def verify(self):
            return None

        def convert(self, _mode):
            return self

        def save(self, path, **_kwargs):
            path.touch()

    def unavailable_prediction(_image):
        raise ConfidenceCalibratorUnavailableError(
            "Generate the candidate by following README.md."
        )

    monkeypatch.setattr(routes, "require_authenticated_user", lambda _request: None)
    monkeypatch.setattr(routes.Image, "open", lambda _source: FakeImage())
    monkeypatch.setattr(routes.ImageOps, "exif_transpose", lambda image: image)
    monkeypatch.setattr(routes, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(
        routes.anomaly_model,
        "predict",
        unavailable_prediction,
    )

    async def upload():
        return await routes.upload_image(
            request=object(),
            file=UploadFile(
                filename="sample.png",
                file=BytesIO(b"test image"),
            ),
            source="laptop",
        )

    with pytest.raises(HTTPException) as error:
        asyncio.run(upload())

    assert error.value.status_code == 503
    assert "README.md" in error.value.detail


@pytest.mark.parametrize("probability", [np.nan, -0.01, 1.01])
def test_invalid_calibrator_outputs_are_rejected(monkeypatch, probability):
    class InvalidCalibrator:
        def predict(self, scores):
            return np.array([probability])

    monkeypatch.setattr(
        confidence_service,
        "load_calibrator",
        lambda: InvalidCalibrator(),
    )

    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        confidence_service.estimate_anomaly_probability(0.5)


def test_calibration_refuses_insufficient_labeled_samples():
    scores = np.linspace(0.1, 0.9, 10)
    labels = np.array([0] * 5 + [1] * 5)

    with pytest.raises(ValueError, match="At least 100"):
        fit_calibrator(scores, labels, "isotonic")


def test_calibration_refuses_too_few_samples_from_either_class():
    scores = np.linspace(0.1, 0.9, 100)
    labels = np.array([0] * 85 + [1] * 15)

    with pytest.raises(ValueError, match="at least 20"):
        validate_calibration_data(scores, labels)


def test_calibration_loader_rejects_partition_sample_overlap(tmp_path):
    data = pd.DataFrame({
        "category": ["good", "good"],
        "filename": ["000.png", "000.png"],
        "split": ["calibration", "validation"],
        "actual_label": [0, 0],
        "anomaly_score": [0.4, 0.4],
    })
    path = tmp_path / "overlapping.csv"
    data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="duplicate sample identifiers"):
        _load_partitions(path)


def test_calibration_can_build_candidate_without_baseline_artifact(
    monkeypatch,
    tmp_path,
    capsys,
):
    rows = []
    for split, samples_per_class in (("calibration", 50), ("validation", 10)):
        for label in (0, 1):
            for index in range(samples_per_class):
                rows.append({
                    "category": "good" if label == 0 else "scratch_head",
                    "filename": f"{split}-{label}-{index}.png",
                    "split": split,
                    "actual_label": label,
                    "anomaly_score": (
                        0.15 + index / 1000
                        if label == 0
                        else 0.75 + index / 1000
                    ),
                })

    csv_path = tmp_path / "labeled_results.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    output_dir = tmp_path / "evaluation"
    monkeypatch.setattr(
        "tools.calibrate_confidence.EXISTING_CALIBRATOR_PATH",
        output_dir / "confidence_calibrator.joblib",
    )
    monkeypatch.setattr(
        "tools.calibrate_confidence.OUTPUT_DIR",
        output_dir,
    )
    monkeypatch.setattr(
        "tools.calibrate_confidence.CANDIDATE_CALIBRATOR_PATH",
        output_dir / "confidence_calibrator_candidate.joblib",
    )
    monkeypatch.setattr(
        "tools.calibrate_confidence.REPORT_PATH",
        output_dir / "confidence_calibration_report.json",
    )

    calibrate_main(["--input", str(csv_path)])

    report = json.loads(
        (output_dir / "confidence_calibration_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["validation_metrics"]["existing"] is None
    assert report["validation_metrics"]["candidate"] is not None
    assert (output_dir / "confidence_calibrator_candidate.joblib").is_file()
    assert "Baseline comparison skipped: no baseline calibrator" in (
        capsys.readouterr().out
    )


def test_probability_does_not_override_classification_or_review(
    isotonic_calibrator,
):
    score = 0.56
    probability = confidence_service.estimate_anomaly_probability(score)
    decision = classify_inspection(
        score,
        {"is_shift_detected": False},
        model_is_anomaly=False,
    )

    assert 0.0 <= probability <= 1.0
    assert decision["inspection_status"] == "review_required"
    assert decision["review_recommended"] is True
    assert decision["decision_method"] == "checkpoint_label_with_review_guard"


def test_probability_and_checkpoint_disagreement_requires_review():
    decision = classify_inspection(
        0.7,
        {"is_shift_detected": False},
        model_is_anomaly=True,
        anomaly_probability=0.4,
    )

    assert decision["inspection_status"] == "review_required"
    assert decision["review_recommended"] is True
    assert decision["review_reason"] == (
        "Calibrated probability disagrees with the checkpoint class"
    )
