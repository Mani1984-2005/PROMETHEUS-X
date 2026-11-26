import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image


def test_real_patchcore_checkpoint_inference(tmp_path, monkeypatch):
    if os.environ.get("PROMETHEUS_RUN_PATCHCORE_INTEGRATION") != "1":
        pytest.skip(
            "Set PROMETHEUS_RUN_PATCHCORE_INTEGRATION=1 to run real checkpoint inference."
        )

    project_root = Path(__file__).resolve().parents[1]
    samples = {
        "recorded_normal": (
            project_root
            / "outputs"
            / "heatmaps"
            / "04201015-bf0c-4d99-ae35-45f4ae33d0b2_original.png"
        ),
        "recorded_defect": (
            project_root
            / "outputs"
            / "heatmaps"
            / "4389f709-74dd-4bf1-afa6-116c6b0d45f4_original.png"
        ),
    }

    from backend.app.services import confidence_service, model_service

    if (
        not model_service.CHECKPOINT_PATH.is_file()
        or not confidence_service.CALIBRATOR_PATH.is_file()
        or not all(path.is_file() for path in samples.values())
    ):
        pytest.skip("Checkpoint, calibrator, or saved sample inputs are unavailable.")

    monkeypatch.setattr(model_service, "HEATMAP_DIR", tmp_path)
    service = model_service.AnomalyModelService()
    service.load_model()

    assert service.model is not None
    assert getattr(service.model, "pre_processor", None) is not None
    print(f"Loaded checkpoint preprocessing: {service.model.pre_processor!r}")

    for sample_name, sample_path in samples.items():
        with Image.open(sample_path) as source:
            image = source.convert("RGB")

        result = service.predict(image)
        assert np.isfinite(result["anomaly_score"])
        assert isinstance(result["is_anomaly"], bool)
        assert 0.0 <= result["calibrated_anomaly_probability"] <= 1.0
        assert result["anomaly_map_diagnostics"]["raw_dimensions"] == {
            "height": 256,
            "width": 256,
        }

        output_names = (
            result["original"],
            result["heatmap"],
            result["overlay"],
            result["mask"],
        )
        assert all(
            name.startswith(f"{result['inspection_id']}_")
            for name in output_names
        )

        output_images = {}
        for kind, name in zip(
            ("original", "heatmap", "overlay", "mask"),
            output_names,
        ):
            with Image.open(tmp_path / name) as saved:
                output_images[kind] = saved.copy()
            assert output_images[kind].size == image.size

        original = np.asarray(output_images["original"].convert("RGB"))
        expected_original = np.asarray(image)
        np.testing.assert_array_equal(original, expected_original)

        overlay = np.asarray(output_images["overlay"].convert("RGB"))
        mask = np.asarray(output_images["mask"].convert("L"))
        assert set(np.unique(mask)).issubset({0, 255})
        predicted_pixels = mask > 0
        np.testing.assert_array_equal(
            overlay[~predicted_pixels],
            original[~predicted_pixels],
        )
        assert result["affected_area_percent"] == pytest.approx(
            round(float(predicted_pixels.mean() * 100), 2)
        )

        print(
            f"{sample_name}: device={service.device}, "
            f"score={result['anomaly_score']:.10f}, "
            f"is_anomaly={result['is_anomaly']}, "
            f"mask_pixels={int(predicted_pixels.sum())}, "
            f"raw_map={result['anomaly_map_diagnostics']['raw_range']}"
        )

    if torch.cuda.is_available():
        service.model.to(torch.device("cpu"))
        service.device = torch.device("cpu")
        with Image.open(samples["recorded_normal"]) as source:
            cpu_result = service.predict(source.convert("RGB"))
        assert np.isfinite(cpu_result["anomaly_score"])
        assert isinstance(cpu_result["is_anomaly"], bool)
        print(
            f"CPU check: score={cpu_result['anomaly_score']:.10f}, "
            f"is_anomaly={cpu_result['is_anomaly']}"
        )
