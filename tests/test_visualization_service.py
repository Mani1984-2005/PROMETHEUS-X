import numpy as np
import pytest

from backend.app.services.visualization_service import (
    colorize_anomaly_map,
    create_defect_overlay,
    inspect_anomaly_map,
    resize_binary_mask,
    resize_anomaly_map,
)
from backend.app.services.review_service import classify_inspection


def test_anomaly_map_diagnostics_keep_raw_values_outside_display_scale():
    anomaly_map = np.array(
        [[-0.25, 0.0], [0.5, 1.5]],
        dtype=np.float32,
    )

    validated, diagnostics = inspect_anomaly_map(anomaly_map)
    heatmap = colorize_anomaly_map(validated)

    assert diagnostics["raw_dimensions"] == {"height": 2, "width": 2}
    assert diagnostics["raw_range"] == {
        "minimum": -0.25,
        "maximum": 1.5,
    }
    assert set(diagnostics["raw_percentiles"]) == {
        "p01", "p50", "p90", "p95", "p99", "p99_9"
    }
    assert diagnostics["visualization_scale"]["clipped_pixel_count"] == 2
    assert heatmap.shape == (2, 2, 3)


def test_anomaly_map_diagnostics_reject_non_finite_values():
    with pytest.raises(ValueError, match="non-finite"):
        inspect_anomaly_map(np.array([[0.0, np.nan]], dtype=np.float32))


@pytest.mark.parametrize(
    "anomaly_map",
    [
        np.array([0.0, 1.0], dtype=np.float32),
        np.empty((0, 0), dtype=np.float32),
        np.zeros((2, 2, 1), dtype=np.float32),
    ],
)
def test_anomaly_map_diagnostics_reject_invalid_shapes(anomaly_map):
    with pytest.raises(ValueError, match="two-dimensional"):
        inspect_anomaly_map(anomaly_map)


def test_continuous_anomaly_map_resize_preserves_shape_and_values():
    anomaly_map = np.array(
        [[0.0, 1.0], [2.0, 3.0]],
        dtype=np.float32,
    )

    resized = resize_anomaly_map(anomaly_map, width=4, height=4)

    assert resized.shape == (4, 4)
    assert resized.dtype == np.float32
    assert 0.0 < resized[1, 1] < 1.0
    assert resized.min() >= anomaly_map.min()
    assert resized.max() <= anomaly_map.max()


def test_color_scale_is_fixed_across_images():
    first = colorize_anomaly_map(
        np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
    )
    second = colorize_anomaly_map(
        np.array([[0.0, 0.5, 5.0]], dtype=np.float32)
    )

    np.testing.assert_array_equal(first[0, 1], second[0, 1])


def test_empty_predicted_mask_keeps_overlay_identical_to_original():
    original = np.full((2, 2, 3), 80, dtype=np.uint8)
    heatmap = np.full((2, 2, 3), (0, 0, 255), dtype=np.uint8)
    mask = np.zeros((2, 2), dtype=bool)

    overlay = create_defect_overlay(original, heatmap, mask)

    np.testing.assert_array_equal(overlay, original)


def test_overlay_colors_only_predicted_pixels():
    original = np.full((2, 2, 3), 80, dtype=np.uint8)
    heatmap = np.full((2, 2, 3), (0, 0, 255), dtype=np.uint8)
    mask = np.array([[True, False], [False, False]])

    overlay = create_defect_overlay(original, heatmap, mask)

    np.testing.assert_array_equal(overlay[0, 1], original[0, 1])
    np.testing.assert_array_equal(overlay[1, 0], original[1, 0])
    assert not np.array_equal(overlay[0, 0], original[0, 0])


def test_binary_mask_resize_uses_nearest_neighbor():
    mask = np.array([[1, 0], [0, 0]], dtype=np.uint8)

    resized = resize_binary_mask(mask, width=4, height=4)

    assert resized.dtype == np.bool_
    assert set(np.unique(resized)).issubset({False, True})
    assert resized.sum() == 4


def test_binary_mask_resize_rejects_non_finite_values():
    mask = np.array([[0.0, np.nan]], dtype=np.float32)

    with pytest.raises(ValueError, match="non-finite"):
        resize_binary_mask(mask, width=2, height=2)


def test_review_guard_uses_checkpoint_class_outside_review_band():
    distribution_shift = {"is_shift_detected": False}

    anomaly = classify_inspection(0.7, distribution_shift, True)
    normal = classify_inspection(0.4, distribution_shift, False)
    checkpoint_wins = classify_inspection(
        0.7,
        distribution_shift,
        False,
    )

    assert anomaly["inspection_status"] == "anomaly"
    assert normal["inspection_status"] == "normal"
    assert checkpoint_wins["inspection_status"] == "normal"
    assert anomaly["decision_threshold_role"] == "review_reference_only"


def test_review_guard_escalates_shift_and_threshold_band():
    shifted = classify_inspection(
        0.3,
        {"is_shift_detected": True},
        False,
    )
    borderline = classify_inspection(
        0.56,
        {"is_shift_detected": False},
        True,
    )

    assert shifted["inspection_status"] == "review_required"
    assert borderline["inspection_status"] == "review_required"
    assert shifted["review_recommended"] is True
    assert borderline["review_recommended"] is True
