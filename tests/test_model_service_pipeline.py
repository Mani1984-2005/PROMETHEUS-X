import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from PIL import Image


def _import_model_service(monkeypatch):
    try:
        return importlib.import_module(
            "backend.app.services.model_service"
        )
    except ModuleNotFoundError as error:
        if error.name not in ("anomalib", "anomalib.models"):
            raise

        anomalib = types.ModuleType("anomalib")
        anomalib.__path__ = []
        models = types.ModuleType("anomalib.models")
        models.Patchcore = type("Patchcore", (), {})
        anomalib.models = models
        monkeypatch.setitem(sys.modules, "anomalib", anomalib)
        monkeypatch.setitem(sys.modules, "anomalib.models", models)
        return importlib.import_module(
            "backend.app.services.model_service"
        )


@pytest.mark.parametrize(
    ("mask_values", "expected_foreground_pixels"),
    [
        ([[0, 0], [0, 0]], 0),
        ([[0, 1], [0, 0]], 4),
    ],
)
def test_predict_saves_aligned_images_and_diagnostics(
    monkeypatch,
    tmp_path,
    mask_values,
    expected_foreground_pixels,
):
    model_service = _import_model_service(monkeypatch)
    monkeypatch.setattr(model_service, "HEATMAP_DIR", tmp_path)
    monkeypatch.setattr(
        model_service,
        "estimate_anomaly_probability",
        lambda score: 0.75,
    )
    monkeypatch.setattr(
        model_service,
        "detect_distribution_shift",
        lambda image: {"is_shift_detected": False},
    )

    prediction = SimpleNamespace(
        pred_score=torch.tensor([0.7]),
        pred_label=torch.tensor([1]),
        anomaly_map=torch.tensor(
            [[[[0.0, 0.2], [0.4, 1.2]]]],
            dtype=torch.float32,
        ),
        pred_mask=torch.tensor(
            [[[[value for value in row] for row in mask_values]]],
            dtype=torch.uint8,
        ),
        pixel_threshold=torch.tensor(0.5),
        image_threshold=torch.tensor(0.6),
    )

    class FakeModel:
        def __call__(self, tensor):
            return prediction

    service = model_service.AnomalyModelService()
    service.model = FakeModel()
    service.device = torch.device("cpu")

    image = Image.fromarray(
        np.full((4, 4, 3), 80, dtype=np.uint8)
    )
    result = service.predict(image)
    json.dumps(result)

    image_names = [
        result["original"],
        result["heatmap"],
        result["overlay"],
        result["mask"],
    ]
    assert len(image_names) == 4
    assert all((tmp_path / name).is_file() for name in image_names)
    assert all(name.startswith(result["inspection_id"]) for name in image_names)
    assert result["anomaly_score"] == pytest.approx(0.7)
    assert result["calibrated_anomaly_probability"] == pytest.approx(0.75)
    assert result["is_anomaly"] is True

    diagnostics = result["anomaly_map_diagnostics"]
    assert diagnostics["raw_dimensions"] == {"height": 2, "width": 2}
    assert diagnostics["raw_range"]["maximum"] == pytest.approx(1.2)
    assert diagnostics["visualization_scale"]["clipped_pixel_count"] == 1
    assert diagnostics["thresholds"]["pixel"]["value"] == pytest.approx(0.5)
    assert result["review"]["inspection_status"] == "anomaly"

    original = cv2.imread(str(tmp_path / result["original"]))
    overlay = cv2.imread(str(tmp_path / result["overlay"]))
    mask = cv2.imread(
        str(tmp_path / result["mask"]),
        cv2.IMREAD_GRAYSCALE,
    ) > 0
    assert int(mask.sum()) == expected_foreground_pixels
    np.testing.assert_array_equal(overlay[~mask], original[~mask])
