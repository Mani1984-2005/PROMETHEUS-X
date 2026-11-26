"""Visualization helpers with a fixed, non-per-image 0-to-1 color scale."""

import cv2
import numpy as np


ANOMALY_MAP_VISUALIZATION_MIN = 0.0
ANOMALY_MAP_VISUALIZATION_MAX = 1.0


def inspect_anomaly_map(anomaly_map):
    anomaly_map = np.asarray(anomaly_map, dtype=np.float32)

    if anomaly_map.ndim != 2 or anomaly_map.size == 0:
        raise ValueError(
            "Anomaly map must be a non-empty two-dimensional array."
        )

    if not np.isfinite(anomaly_map).all():
        raise ValueError("Anomaly map contains non-finite values.")

    percentiles = np.percentile(
        anomaly_map,
        [1, 50, 90, 95, 99, 99.9],
    )
    clipped_pixels = int(
        np.count_nonzero(
            (anomaly_map < ANOMALY_MAP_VISUALIZATION_MIN)
            | (anomaly_map > ANOMALY_MAP_VISUALIZATION_MAX)
        )
    )

    diagnostics = {
        "raw_dimensions": {
            "height": int(anomaly_map.shape[0]),
            "width": int(anomaly_map.shape[1]),
        },
        "raw_range": {
            "minimum": float(anomaly_map.min()),
            "maximum": float(anomaly_map.max()),
        },
        "raw_percentiles": {
            name: float(value)
            for name, value in zip(
                ("p01", "p50", "p90", "p95", "p99", "p99_9"),
                percentiles,
            )
        },
        "visualization_scale": {
            "minimum": ANOMALY_MAP_VISUALIZATION_MIN,
            "maximum": ANOMALY_MAP_VISUALIZATION_MAX,
            "colormap": "JET",
            "clipped_pixel_count": clipped_pixels,
        },
    }

    return anomaly_map, diagnostics


def resize_anomaly_map(anomaly_map, width, height):
    return cv2.resize(
        anomaly_map.astype(np.float32, copy=False),
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )


def colorize_anomaly_map(anomaly_map):
    scaled = (
        (anomaly_map - ANOMALY_MAP_VISUALIZATION_MIN)
        / (
            ANOMALY_MAP_VISUALIZATION_MAX
            - ANOMALY_MAP_VISUALIZATION_MIN
        )
    )
    heatmap_uint8 = (np.clip(scaled, 0.0, 1.0) * 255).astype(np.uint8)
    return cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)


def resize_binary_mask(predicted_mask, width, height):
    predicted_mask = np.asarray(predicted_mask)

    if predicted_mask.ndim != 2 or predicted_mask.size == 0:
        raise ValueError(
            "Predicted mask must be a non-empty two-dimensional array."
        )
    if not np.isfinite(predicted_mask).all():
        raise ValueError("Predicted mask contains non-finite values.")

    binary_mask = (predicted_mask > 0).astype(np.uint8)
    resized_mask = cv2.resize(
        binary_mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )
    return resized_mask > 0


def create_defect_overlay(original_bgr, heatmap_bgr, predicted_mask):
    if (
        original_bgr.ndim != 3
        or heatmap_bgr.shape != original_bgr.shape
        or predicted_mask.shape != original_bgr.shape[:2]
    ):
        raise ValueError(
            "Original image, heatmap and predicted mask must be aligned."
        )

    blended = cv2.addWeighted(
        original_bgr,
        0.55,
        heatmap_bgr,
        0.45,
        0,
    )
    return np.where(predicted_mask[..., None], blended, original_bgr)
