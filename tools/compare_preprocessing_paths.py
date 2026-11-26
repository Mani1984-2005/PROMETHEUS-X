"""Compare two preprocessing paths for the PROMETHEUS-X PatchCore checkpoint.

Both paths start from the same raw input (RGB, float32, scaled to [0, 1],
NCHW, batch dimension added) and rely on the model's own pre-processor to
resize and normalize. This script never resizes or normalizes the input
itself, so preprocessing is applied exactly once per path.

Path A - standard inference/export transform (what ``model(tensor)``
applies by default and what the backend / existing evaluator use):
    checkpoint ``export_transform`` = Resize 256x256 bilinear
    antialias=False + ImageNet normalization.

Path B - training-style transform:
    checkpoint training ``transform`` = Resize 256x256 bilinear
    antialias=True + ImageNet normalization.

Path B is executed by temporarily pointing ``pre_processor.export_transform``
at the training transform. The original object is restored in a
``try/finally`` block. The checkpoint file is only read, never written.

The dataset selection, 70/30 per-category split (random_state=42),
ground-truth mask loading and metric calculation logic are copied verbatim
from ``tools/evaluate_six_categories.py`` so results are directly comparable.

Outputs (new timestamped directory, never overwriting a previous run):
    preprocessing_comparison.csv
    preprocessing_comparison_summary.json
    preprocessing_comparison_report.md
"""

from pathlib import Path
from datetime import datetime
import argparse
import csv
import json
import os
import platform

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from torchvision.transforms.v2 import Normalize, Resize
import torchvision
import anomalib
from anomalib.models import Patchcore


ROOT = Path(__file__).resolve().parents[1]
DATASET = Path(os.environ.get(
    "PROMETHEUS_DATASET_DIR",
    str(ROOT / "datasets" / "MVTecAD" / "screw"),
))
CHECKPOINT = Path(os.environ.get(
    "PROMETHEUS_PATCHCORE_CHECKPOINT",
    str(
        ROOT
        / "models"
        / "checkpoints"
        / "patchcore_screw"
        / "Patchcore"
        / "MVTecAD"
        / "screw"
        / "latest"
        / "weights"
        / "lightning"
        / "model.ckpt"
    ),
))
BASELINE_ROOT = ROOT / "outputs" / "experiments" / "six_category"
BASELINE_RUN = (
    Path(os.environ["PROMETHEUS_BASELINE_RUN"])
    if os.environ.get("PROMETHEUS_BASELINE_RUN")
    else None
)
OUTPUT_ROOT = Path(os.environ.get(
    "PROMETHEUS_PREPROCESSING_OUTPUT_DIR",
    str(ROOT / "outputs" / "experiments" / "preprocessing_parity"),
))

CATEGORIES = [
    "good",
    "manipulated_front",
    "scratch_head",
    "scratch_neck",
    "thread_side",
    "thread_top",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PATH_A = "export"
PATH_B = "training"

PATH_DESCRIPTIONS = {
    PATH_A: (
        "Standard inference/export transform: RGB float32 [0,1] input, "
        "checkpoint export_transform = Resize 256x256 bilinear "
        "antialias=False + ImageNet normalization."
    ),
    PATH_B: (
        "Training-style transform: identical RGB float32 [0,1] input, "
        "checkpoint training transform = Resize 256x256 bilinear "
        "antialias=True + ImageNet normalization."
    ),
}


# ---------------------------------------------------------------------------
# Dataset selection and ground truth - copied verbatim from
# evaluate_six_categories.py so the split is bit-for-bit identical.
# ---------------------------------------------------------------------------

def get_images(folder):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )


def prepare_split():
    records = []

    for category in CATEGORIES:
        folder = DATASET / "test" / category

        if not folder.exists():
            raise FileNotFoundError(f"Missing category folder: {folder}")

        images = get_images(folder)

        if len(images) < 2:
            raise RuntimeError(f"Not enough images in {folder}")

        calibration, validation = train_test_split(
            images,
            test_size=0.30,
            random_state=42,
        )

        for path in calibration:
            records.append((category, path, "calibration"))

        for path in validation:
            records.append((category, path, "validation"))

    return records


def load_ground_truth(category, image_path, size):
    if category == "good":
        return np.zeros((size[1], size[0]), dtype=np.uint8)

    mask_path = (
        DATASET / "ground_truth" / category
        / f"{image_path.stem}_mask.png"
    )

    if not mask_path.exists():
        raise FileNotFoundError(f"Missing ground-truth mask: {mask_path}")

    with Image.open(mask_path) as image:
        mask = image.convert("L").resize(
            size,
            Image.Resampling.NEAREST,
        )

    return (np.array(mask) > 0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Transform inspection / verification
# ---------------------------------------------------------------------------

def describe_transform(transform):
    """Return a JSON-safe description of a torchvision transform pipeline."""
    if transform is None:
        return None

    steps = []
    for step in transform.transforms:
        info = {"class": type(step).__name__}
        if isinstance(step, Resize):
            info["size"] = [int(v) for v in (step.size if isinstance(step.size, (tuple, list)) else (step.size, step.size))]
            info["interpolation"] = str(step.interpolation)
            info["antialias"] = bool(step.antialias)
        elif isinstance(step, Normalize):
            info["mean"] = [float(v) for v in step.mean]
            info["std"] = [float(v) for v in step.std]
        steps.append(info)
    return steps


def get_resize_antialias(transform):
    """Return the antialias flag of the first Resize in a transform."""
    for step in transform.transforms:
        if isinstance(step, Resize):
            return bool(step.antialias)
    return None


def verify_transforms(model, device):
    """Confirm which transform the loaded model actually applies.

    Checks performed:
    1. ``model.pre_processor(x)`` (used inside ``model.forward``) must equal
       ``model.pre_processor.export_transform(x)``.
    2. Export transform output must differ from training transform output on
       a non-constant probe image (the two paths must really differ).
    3. The pre-processor output must be 1x3x256x256 with ImageNet
       normalization applied to a constant 0.5 input.
    """
    # Probe at 700x700 (the real MVTec image size) so the Resize actually
    # downscales - antialias only affects downscaling.
    generator = torch.Generator().manual_seed(0)
    probe = torch.rand((1, 3, 700, 700), generator=generator).to(device)

    with torch.inference_mode():
        via_forward = model.pre_processor(probe)
        via_export = model.pre_processor.export_transform(probe)
        via_training = model.pre_processor.transform(probe)

    forward_vs_export = float((via_forward - via_export).abs().max())
    export_vs_training = float((via_export - via_training).abs().max())

    constant = torch.full((1, 3, 32, 32), 0.5, device=device)
    with torch.inference_mode():
        normalized = model.pre_processor(constant)

    expected_c0 = (0.5 - 0.485) / 0.229
    expected_c1 = (0.5 - 0.456) / 0.224
    expected_c2 = (0.5 - 0.406) / 0.225
    normalization_error = float(
        max(
            abs(float(normalized[0, 0, 0, 0]) - expected_c0),
            abs(float(normalized[0, 1, 0, 0]) - expected_c1),
            abs(float(normalized[0, 2, 0, 0]) - expected_c2),
        )
    )

    result = {
        "forward_uses_export_transform_max_abs_diff": forward_vs_export,
        "export_vs_training_max_abs_diff": export_vs_training,
        "forward_output_shape": list(via_forward.shape),
        "imagenet_normalization_max_abs_error": normalization_error,
        "input_size_property": (
            list(model.input_size) if model.input_size else None
        ),
    }

    if forward_vs_export != 0.0:
        raise RuntimeError(
            "model.pre_processor() does not match export_transform "
            f"(max abs diff {forward_vs_export})"
        )
    if export_vs_training <= 0.0:
        raise RuntimeError(
            "Export and training transforms produce identical outputs; "
            "the comparison would be meaningless."
        )
    if tuple(via_forward.shape) != (1, 3, 256, 256):
        raise RuntimeError(
            f"Unexpected pre-processor output shape {tuple(via_forward.shape)}"
        )
    if normalization_error > 1e-5:
        raise RuntimeError(
            f"ImageNet normalization not applied as expected "
            f"(max abs error {normalization_error})"
        )

    return result


# ---------------------------------------------------------------------------
# Inference - identical raw-input handling for both paths
# ---------------------------------------------------------------------------

def run_path(model, samples, tag, device):
    """Run one preprocessing path over all samples.

    Each sample is (category, path, split, ground_truth, actual_label,
    height, width). The raw tensor passed to the model is only scaled to
    [0, 1]; resize and normalization happen inside the model pre-processor.
    """
    results = []

    for index, sample in enumerate(samples, 1):
        category, path, split, ground_truth, actual_label, height, width = sample

        with Image.open(path) as source:
            image = source.convert("RGB")
            original = np.array(image)

        array = original.astype(np.float32) / 255.0
        tensor = torch.from_numpy(array)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(device)

        with torch.inference_mode():
            prediction = model(tensor)

        score = float(
            prediction.pred_score.detach().cpu().flatten()[0].item()
        )
        label = int(
            prediction.pred_label.detach().cpu().flatten()[0].item()
        )

        mask_native = (
            prediction.pred_mask.detach().cpu().squeeze().numpy()
        )
        mask_native = (mask_native > 0).astype(np.uint8)

        mask_original = mask_native
        if mask_original.shape != (height, width):
            mask_image = Image.fromarray(mask_original * 255)
            mask_image = mask_image.resize(
                (width, height),
                Image.Resampling.NEAREST,
            )
            mask_original = (
                np.array(mask_image) > 0
            ).astype(np.uint8)

        results.append({
            "score": score,
            "label": label,
            "mask_native": mask_native,
            "mask_original": mask_original,
            "ground_truth": ground_truth,
            "actual_label": actual_label,
        })

        print(
            f"[{tag} {index}/{len(samples)}] "
            f"{category}/{path.name} "
            f"score={score:.4f} label={label} split={split}"
        )

    return results


# ---------------------------------------------------------------------------
# Metric helpers (same calculation logic as evaluate_six_categories.py)
# ---------------------------------------------------------------------------

def image_metrics(rows):
    """Image-level metrics for a list of row dicts.

    AUROC and average precision require both classes present; F1, precision
    and recall are always computed (same formulas as
    evaluate_six_categories.py).
    """
    actual = [row["actual_label"] for row in rows]
    scores = [row["score"] for row in rows]
    predictions = [row["label"] for row in rows]

    if not rows:
        return {
            "image_auroc": None,
            "image_average_precision": None,
            "image_f1": None,
            "image_precision": None,
            "image_recall": None,
            "n": 0,
            "note": "no rows",
        }

    has_both_classes = len(set(actual)) >= 2

    result = {
        "image_auroc": (
            float(roc_auc_score(actual, scores))
            if has_both_classes else None
        ),
        "image_average_precision": (
            float(average_precision_score(actual, scores))
            if has_both_classes else None
        ),
        "image_f1": float(
            f1_score(actual, predictions, zero_division=0)
        ),
        "image_precision": float(
            precision_score(actual, predictions, zero_division=0)
        ),
        "image_recall": float(
            recall_score(actual, predictions, zero_division=0)
        ),
        "n": len(rows),
    }
    if not has_both_classes:
        result["note"] = "single class present; AUROC/AP undefined"
    return result


def pixel_metrics(tp, fp, fn, tn):
    precision = (
        tp / (tp + fp) if tp + fp else 0.0
    )
    recall = (
        tp / (tp + fn) if tp + fn else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def mask_agreement(a, b):
    """Changed pixels, IoU and Dice between two binary masks."""
    if a.shape != b.shape:
        raise ValueError(f"Mask shape mismatch: {a.shape} vs {b.shape}")

    total = int(a.size)
    changed = int((a != b).sum())
    intersection = int(np.logical_and(a == 1, b == 1).sum())
    union = int(np.logical_or(a == 1, b == 1).sum())
    a_sum = int(a.sum())
    b_sum = int(b.sum())

    iou = intersection / union if union else 1.0
    dice_denom = a_sum + b_sum
    dice = (2 * intersection / dice_denom) if dice_denom else 1.0

    return {
        "total_pixels": total,
        "changed_pixels": changed,
        "changed_percent": 100.0 * changed / total if total else 0.0,
        "iou": float(iou),
        "dice": float(dice),
    }


def gt_localization(pred, gt):
    """IoU / Dice of a predicted mask against a non-empty ground truth."""
    if int(gt.sum()) == 0:
        return None, None
    intersection = int(np.logical_and(pred == 1, gt == 1).sum())
    union = int(np.logical_or(pred == 1, gt == 1).sum())
    denom = int(pred.sum()) + int(gt.sum())
    iou = intersection / union if union else 0.0
    dice = (2 * intersection / denom) if denom else 0.0
    return float(iou), float(dice)


def safe_corr(values_a, values_b, method):
    """Pearson/Spearman correlation that tolerates constant inputs."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.size < 2 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    if method == "pearson":
        return float(np.corrcoef(a, b)[0, 1])
    return float(spearmanr(a, b).statistic)


def find_latest_baseline_run(output_root):
    runs = [
        path
        for path in output_root.glob("run_*")
        if path.is_dir()
        and (path / "six_category_results.csv").is_file()
    ]
    return max(runs, key=lambda path: path.name) if runs else None


# ---------------------------------------------------------------------------
# Baseline parity check (read-only)
# ---------------------------------------------------------------------------

def check_baseline_parity(records):
    """Confirm the split matches the previous six-category baseline run."""
    if BASELINE_RUN is None:
        return {"baseline_available": False}

    csv_path = BASELINE_RUN / "six_category_results.csv"
    if not csv_path.exists():
        return {"baseline_available": False}

    with open(csv_path, newline="", encoding="utf-8") as file:
        baseline_rows = list(csv.DictReader(file))

    baseline = sorted(
        (row["filename"], row["category"], row["split"])
        for row in baseline_rows
    )
    current = sorted(
        (path.name, category, split)
        for category, path, split in records
    )

    return {
        "baseline_available": True,
        "baseline_csv": str(csv_path),
        "identical_split": baseline == current,
        "baseline_images": len(baseline),
        "current_images": len(current),
    }


def load_baseline_metrics():
    if BASELINE_RUN is None:
        return None

    summary_path = BASELINE_RUN / "six_category_summary.json"
    if not summary_path.exists():
        return None
    with open(summary_path, encoding="utf-8") as file:
        return json.load(file)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def fmt(value, nd=4):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{nd}f}"
    return str(value)


def build_report(summary):
    image_val = summary["image_metrics"]["validation"]
    pixel_val = summary["pixel_metrics"]["validation"]
    scores = summary["score_comparison"]
    masks = summary["mask_comparison"]
    parity = summary["baseline_parity"]
    verification = summary["transform_verification"]

    lines = []
    lines.append("# Preprocessing Path Comparison Report")
    lines.append("")
    lines.append(f"- Run: `{summary['run_id']}`")
    lines.append(f"- Generated: {summary['timestamp']}")
    lines.append(f"- Device: {summary['device']} ({summary['device_name']})")
    lines.append(f"- Checkpoint: `{summary['checkpoint']}`")
    lines.append(f"- Dataset: `{summary['dataset']}` (read-only)")
    lines.append(
        f"- Images: {summary['total_images']} "
        f"({summary['calibration_images']} calibration / "
        f"{summary['validation_images']} validation, "
        "per-category 70/30 split with `random_state=42`)"
    )
    lines.append("")
    lines.append("## What was compared")
    lines.append("")
    lines.append(f"- **Path A ({PATH_A})**: {PATH_DESCRIPTIONS[PATH_A]}")
    lines.append(f"- **Path B ({PATH_B})**: {PATH_DESCRIPTIONS[PATH_B]}")
    lines.append("")
    lines.append(
        "Both paths receive the identical raw tensor "
        "(RGB, float32, scaled to [0, 1], NCHW, batch dimension). "
        "The model's own pre-processor performs the resize and ImageNet "
        "normalization; no manual resize or normalization is applied by this "
        "script, so preprocessing happens exactly once per path. The same "
        "checkpoint, ground-truth masks and metric code are used for both."
    )
    lines.append("")
    lines.append("## Transform verification")
    lines.append("")
    lines.append(
        "| Check | Value |\n|---|---|"
    )
    lines.append(
        "| `model.pre_processor(x)` vs `export_transform(x)` "
        "(max abs diff) | "
        f"{fmt(verification['forward_uses_export_transform_max_abs_diff'], 6)} |"
    )
    lines.append(
        "| `export_transform` vs training `transform` "
        "(max abs diff on probe) | "
        f"{fmt(verification['export_vs_training_max_abs_diff'], 6)} |"
    )
    lines.append(
        "| Pre-processor output shape | "
        f"`{verification['forward_output_shape']}` |"
    )
    lines.append(
        "| ImageNet normalization max abs error | "
        f"{fmt(verification['imagenet_normalization_max_abs_error'], 8)} |"
    )
    lines.append(
        "| Training Resize antialias | "
        f"`{summary['transforms']['training_resize_antialias']}` |"
    )
    lines.append(
        "| Export Resize antialias | "
        f"`{summary['transforms']['export_resize_antialias']}` |"
    )
    lines.append(
        "| `export_transform` restored after run | "
        f"`{summary['transform_swap_restored']}` |"
    )
    lines.append("")
    lines.append(
        "The loaded model's `forward()` applies the **export transform** "
        "(antialias=False). Path B was produced by temporarily pointing "
        "`export_transform` at the training transform inside a "
        "`try/finally` block; the checkpoint was never modified."
    )
    lines.append("")
    lines.append("## Split parity with baseline")
    lines.append("")
    if parity.get("baseline_available"):
        lines.append(
            f"- Identical image/split selection as "
            f"`six_category/run_20261126_053126`: "
            f"**{parity['identical_split']}** "
            f"({parity['current_images']} images)."
        )
    else:
        lines.append("- Baseline run not found; parity not checked.")
    lines.append("")
    lines.append("## Image-level metrics (validation split)")
    lines.append("")
    lines.append("| Metric | Path A (export) | Path B (training) | Delta (B - A) |")
    lines.append("|---|---|---|---|")
    for key in (
        "image_auroc",
        "image_average_precision",
        "image_f1",
        "image_precision",
        "image_recall",
    ):
        a = image_val[PATH_A][key]
        b = image_val[PATH_B][key]
        delta = (b - a) if (a is not None and b is not None) else None
        lines.append(
            f"| {key} | {fmt(a)} | {fmt(b)} | {fmt(delta)} |"
        )
    lines.append("")
    lines.append("## Pixel-level metrics (validation split)")
    lines.append("")
    lines.append("| Metric | Path A (export) | Path B (training) | Delta (B - A) |")
    lines.append("|---|---|---|---|")
    for key in ("precision", "recall", "f1"):
        a = pixel_val[PATH_A][key]
        b = pixel_val[PATH_B][key]
        lines.append(
            f"| {key} | {fmt(a)} | {fmt(b)} | {fmt(b - a)} |"
        )
    lines.append("")
    lines.append(
        f"Confusion counts (path A): TP={pixel_val[PATH_A]['tp']}, "
        f"FP={pixel_val[PATH_A]['fp']}, FN={pixel_val[PATH_A]['fn']}, "
        f"TN={pixel_val[PATH_A]['tn']}"
    )
    lines.append("")
    lines.append(
        f"Confusion counts (path B): TP={pixel_val[PATH_B]['tp']}, "
        f"FP={pixel_val[PATH_B]['fp']}, FN={pixel_val[PATH_B]['fn']}, "
        f"TN={pixel_val[PATH_B]['tn']}"
    )
    lines.append("")
    lines.append("## Score comparison")
    lines.append("")
    lines.append(f"- Pearson correlation (all images): {fmt(scores['pearson_all'])}")
    lines.append(
        f"- Spearman correlation (all images): {fmt(scores['spearman_all'])}"
    )
    lines.append(
        f"- Mean absolute score difference: {fmt(scores['mean_abs_diff'], 6)}"
    )
    lines.append(
        f"- Max absolute score difference: {fmt(scores['max_abs_diff'], 6)} "
        f"(`{scores['max_abs_diff_image']}`)"
    )
    lines.append(
        f"- Images with a changed image-level classification: "
        f"**{summary['label_change_count']}** "
        f"of {summary['total_images']}"
    )
    lines.append("")
    if summary["label_changes"]:
        lines.append("| Filename | Category | Split | Score A | Score B | Label A | Label B |")
        lines.append("|---|---|---|---|---|---|---|")
        for change in summary["label_changes"]:
            lines.append(
                f"| {change['filename']} | {change['category']} | "
                f"{change['split']} | {fmt(change['score_export'])} | "
                f"{fmt(change['score_training'])} | "
                f"{change['label_export']} | {change['label_training']} |"
            )
        lines.append("")
    lines.append("## Mask comparison (path A vs path B)")
    lines.append("")
    lines.append(
        f"- Pixels compared (native 256x256, all images): "
        f"{masks['native']['total_pixels']}"
    )
    lines.append(
        f"- Changed pixels (native): {masks['native']['changed_pixels']} "
        f"({fmt(masks['native']['changed_percent'], 4)}%)"
    )
    lines.append(
        f"- Changed pixels (original resolution): "
        f"{masks['original']['changed_pixels']} "
        f"({fmt(masks['original']['changed_percent'], 4)}%)"
    )
    lines.append(
        f"- Mean IoU between the two predicted masks (native): "
        f"{fmt(masks['mean_iou_native'])}"
    )
    lines.append(
        f"- Mean Dice between the two predicted masks (native): "
        f"{fmt(masks['mean_dice_native'])}"
    )
    lines.append(
        f"- Images with any mask change: {masks['images_with_any_change']} "
        f"of {summary['total_images']}"
    )
    lines.append("")
    lines.append("## Per-category results")
    lines.append("")
    lines.append(
        "| Category | N | Mean score A | Mean score B | Mean abs diff "
        "| Max abs diff | Label changes | Mask changed % (mean) | "
        "IoU A vs GT | IoU B vs GT |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for category in CATEGORIES:
        entry = summary["per_category"][category]
        lines.append(
            f"| {category} | {entry['n']} | "
            f"{fmt(entry['mean_score_export'])} | "
            f"{fmt(entry['mean_score_training'])} | "
            f"{fmt(entry['mean_abs_score_diff'], 6)} | "
            f"{fmt(entry['max_abs_score_diff'], 6)} | "
            f"{entry['label_changes']} | "
            f"{fmt(entry['mask_changed_percent_mean'], 4)} | "
            f"{fmt(entry['gt_iou_mean_export'])} | "
            f"{fmt(entry['gt_iou_mean_training'])} |"
        )
    lines.append("")
    if parity.get("baseline_available") and summary.get("baseline_metric_deltas"):
        lines.append("## Parity with the previous six-category baseline")
        lines.append("")
        lines.append(
            "Path A should reproduce `six_category/run_20261126_053126` "
            "because it is the same pipeline (same split, same raw-input "
            "handling, export transform inside `model(tensor)`):"
        )
        lines.append("")
        lines.append("| Metric | Baseline | Path A (export) | Abs diff |")
        lines.append("|---|---|---|---|")
        for key, value in summary["baseline_metric_deltas"].items():
            lines.append(
                f"| {key} | {fmt(value['baseline'])} | "
                f"{fmt(value['export_path'])} | {fmt(value['abs_diff'], 8)} |"
            )
        lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(summary["interpretation"])
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    for limitation in summary["limitations"]:
        lines.append(f"- {limitation}")
    lines.append("")
    lines.append("## Recommendation")
    lines.append("")
    lines.append(summary["recommendation"])
    lines.append("")
    lines.append(
        "Development-only experiment on MVTec AD screw test images. "
        "Not independent factory validation or a production guarantee."
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    global DATASET, CHECKPOINT, BASELINE_RUN, OUTPUT_ROOT

    parser = argparse.ArgumentParser(
        description="Compare export vs training preprocessing paths."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET,
        help="MVTec AD screw dataset root (or PROMETHEUS_DATASET_DIR).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT,
        help=(
            "PatchCore checkpoint (or PROMETHEUS_PATCHCORE_CHECKPOINT)."
        ),
    )
    parser.add_argument(
        "--baseline-run",
        type=Path,
        default=BASELINE_RUN,
        help=(
            "Optional six-category run directory. Defaults to the latest "
            "run under outputs/experiments/six_category, if available, or "
            "PROMETHEUS_BASELINE_RUN."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT,
        help=(
            "Directory for new timestamped results "
            "(or PROMETHEUS_PREPROCESSING_OUTPUT_DIR)."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only run the first N samples (smoke test).",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Run everything but do not write any output files.",
    )
    args = parser.parse_args(argv)

    DATASET = args.dataset
    CHECKPOINT = args.checkpoint
    OUTPUT_ROOT = args.output_root
    BASELINE_RUN = args.baseline_run
    if BASELINE_RUN is None:
        BASELINE_RUN = find_latest_baseline_run(BASELINE_ROOT)
    if BASELINE_RUN is not None and not BASELINE_RUN.is_dir():
        raise FileNotFoundError(f"Baseline run directory missing: {BASELINE_RUN}")

    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset missing: {DATASET}")
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint missing: {CHECKPOINT}")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = OUTPUT_ROOT / f"run_{run_id}"

    print("Loading PatchCore checkpoint...")
    print("Device:", DEVICE)
    print("Dataset:", DATASET)
    print("Checkpoint:", CHECKPOINT)
    if not args.no_write:
        output.mkdir(parents=True, exist_ok=False)
        print("Output:", output)

    model = Patchcore.load_from_checkpoint(
        str(CHECKPOINT),
        map_location="cpu",
    )
    model.eval()
    model.to(DEVICE)

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # --- Verify the actual transforms applied by the loaded model ---------
    training_transform = model.pre_processor.transform
    export_transform = model.pre_processor.export_transform

    transforms_info = {
        "training": describe_transform(training_transform),
        "export": describe_transform(export_transform),
        "training_resize_antialias": get_resize_antialias(training_transform),
        "export_resize_antialias": get_resize_antialias(export_transform),
    }
    print("\nTraining transform:", json.dumps(transforms_info["training"]))
    print("Export transform:", json.dumps(transforms_info["export"]))

    if transforms_info["training_resize_antialias"] is not True:
        raise RuntimeError(
            "Expected training transform Resize antialias=True, got "
            f"{transforms_info['training_resize_antialias']}"
        )
    if transforms_info["export_resize_antialias"] is not False:
        raise RuntimeError(
            "Expected export transform Resize antialias=False, got "
            f"{transforms_info['export_resize_antialias']}"
        )

    verification = verify_transforms(model, DEVICE)
    print("Transform verification:", json.dumps(verification, indent=2))

    # --- Dataset split (identical to evaluate_six_categories.py) ---------
    records = prepare_split()
    if args.limit is not None:
        records = records[: args.limit]
        print(f"\nSmoke test limit: first {len(records)} samples")
    else:
        print("\nTotal images:", len(records))

    parity = (
        check_baseline_parity(records)
        if args.limit is None
        else {
            "baseline_available": True,
            "identical_split": None,
            "note": "skipped because --limit was used (smoke test)",
        }
    )
    if parity.get("identical_split") is False:
        raise RuntimeError(
            "Split does not match the baseline six-category run; "
            "aborting to avoid an incomparable experiment."
        )
    print("Baseline split parity:", json.dumps(parity))

    # Load identical ground truth once, reuse for both paths.
    samples = []
    for category, path, split in records:
        with Image.open(path) as source:
            width, height = source.size
        ground_truth = load_ground_truth(category, path, (width, height))
        actual_label = 0 if category == "good" else 1
        samples.append(
            (category, path, split, ground_truth, actual_label, height, width)
        )

    # --- Run both paths; restore export_transform in finally -------------
    original_export_transform = model.pre_processor.export_transform
    swap_restored = False

    try:
        print("\n========== PATH A: export transform ==========\n")
        results_a = run_path(model, samples, PATH_A, DEVICE)

        print("\n========== PATH B: training transform ==========\n")
        model.pre_processor.export_transform = training_transform
        results_b = run_path(model, samples, PATH_B, DEVICE)
    finally:
        model.pre_processor.export_transform = original_export_transform
        swap_restored = (
            model.pre_processor.export_transform is original_export_transform
        )

    if not swap_restored:
        raise RuntimeError("export_transform was not restored correctly")

    # Determinism check: re-run the first sample with path A after restore.
    if len(samples) > 0:
        rerun = run_path(model, samples[:1], "A-repeat", DEVICE)
        determinism_score_diff = abs(
            rerun[0]["score"] - results_a[0]["score"]
        )
        determinism_mask_diff = int(
            (rerun[0]["mask_native"] != results_a[0]["mask_native"]).sum()
        )
    else:
        determinism_score_diff = None
        determinism_mask_diff = None

    print("\nAnalyzing results...")

    # --- Pair up results -------------------------------------------------
    # Sanity: path B produced the same number of results.
    if len(results_b) != len(samples):
        raise RuntimeError("Path A and path B produced different counts")

    # --- Per-image comparison rows ---------------------------------------
    rows = []
    total_native_changed = 0
    total_native_pixels = 0
    total_original_changed = 0
    total_original_pixels = 0
    iou_native_values = []
    dice_native_values = []
    images_with_any_change = 0
    label_changes = []

    for entry_a, entry_b, sample in zip(results_a, results_b, samples):
        category, path, split, ground_truth, actual_label, height, width = sample

        mask_a_native = entry_a["mask_native"]
        mask_b_native = entry_b["mask_native"]
        mask_a_orig = entry_a["mask_original"]
        mask_b_orig = entry_b["mask_original"]

        native_cmp = mask_agreement(mask_a_native, mask_b_native)
        original_cmp = mask_agreement(mask_a_orig, mask_b_orig)

        total_native_changed += native_cmp["changed_pixels"]
        total_native_pixels += native_cmp["total_pixels"]
        total_original_changed += original_cmp["changed_pixels"]
        total_original_pixels += original_cmp["total_pixels"]
        iou_native_values.append(native_cmp["iou"])
        dice_native_values.append(native_cmp["dice"])
        if native_cmp["changed_pixels"] > 0:
            images_with_any_change += 1

        label_changed = int(entry_a["label"]) != int(entry_b["label"])
        if label_changed:
            label_changes.append({
                "filename": path.name,
                "category": category,
                "split": split,
                "score_export": entry_a["score"],
                "score_training": entry_b["score"],
                "label_export": entry_a["label"],
                "label_training": entry_b["label"],
            })

        gt_iou_a, gt_dice_a = gt_localization(mask_a_orig, ground_truth)
        gt_iou_b, gt_dice_b = gt_localization(mask_b_orig, ground_truth)

        tp_a = int(np.logical_and(mask_a_orig == 1, ground_truth == 1).sum())
        fp_a = int(np.logical_and(mask_a_orig == 1, ground_truth == 0).sum())
        fn_a = int(np.logical_and(mask_a_orig == 0, ground_truth == 1).sum())
        tn_a = int(np.logical_and(mask_a_orig == 0, ground_truth == 0).sum())

        tp_b = int(np.logical_and(mask_b_orig == 1, ground_truth == 1).sum())
        fp_b = int(np.logical_and(mask_b_orig == 1, ground_truth == 0).sum())
        fn_b = int(np.logical_and(mask_b_orig == 0, ground_truth == 1).sum())
        tn_b = int(np.logical_and(mask_b_orig == 0, ground_truth == 0).sum())

        rows.append({
            "filename": path.name,
            "category": category,
            "split": split,
            "actual_label": actual_label,
            "score_export": round(entry_a["score"], 6),
            "score_training": round(entry_b["score"], 6),
            "score_diff": round(entry_b["score"] - entry_a["score"], 6),
            "abs_score_diff": round(abs(entry_b["score"] - entry_a["score"]), 6),
            "label_export": entry_a["label"],
            "label_training": entry_b["label"],
            "label_changed": int(label_changed),
            "mask_changed_pixels_native": native_cmp["changed_pixels"],
            "mask_changed_percent_native": round(native_cmp["changed_percent"], 4),
            "mask_changed_pixels_original": original_cmp["changed_pixels"],
            "mask_changed_percent_original": round(original_cmp["changed_percent"], 4),
            "mask_iou_export_vs_training": round(native_cmp["iou"], 6),
            "mask_dice_export_vs_training": round(native_cmp["dice"], 6),
            "pred_area_export_percent": round(float(mask_a_orig.mean()) * 100, 4),
            "pred_area_training_percent": round(float(mask_b_orig.mean()) * 100, 4),
            "ground_truth_area_percent": round(float(ground_truth.mean()) * 100, 4),
            "gt_iou_export": None if gt_iou_a is None else round(gt_iou_a, 6),
            "gt_dice_export": None if gt_dice_a is None else round(gt_dice_a, 6),
            "gt_iou_training": None if gt_iou_b is None else round(gt_iou_b, 6),
            "gt_dice_training": None if gt_dice_b is None else round(gt_dice_b, 6),
            "tp_export": tp_a,
            "fp_export": fp_a,
            "fn_export": fn_a,
            "tn_export": tn_a,
            "tp_training": tp_b,
            "fp_training": fp_b,
            "fn_training": fn_b,
            "tn_training": tn_b,
        })

    # --- Aggregate metrics ------------------------------------------------
    def subset_rows(split=None, category=None):
        selected = []
        for row, sample in zip(rows, samples):
            if split is not None and sample[2] != split:
                continue
            if category is not None and sample[0] != category:
                continue
            selected.append(row)
        return selected

    image_metrics_block = {
        "validation": {
            PATH_A: image_metrics([
                {"actual_label": r["actual_label"],
                 "score": r["score_export"],
                 "label": r["label_export"]}
                for r in subset_rows(split="validation")
            ]),
            PATH_B: image_metrics([
                {"actual_label": r["actual_label"],
                 "score": r["score_training"],
                 "label": r["label_training"]}
                for r in subset_rows(split="validation")
            ]),
        },
        "all": {
            PATH_A: image_metrics([
                {"actual_label": r["actual_label"],
                 "score": r["score_export"],
                 "label": r["label_export"]}
                for r in subset_rows()
            ]),
            PATH_B: image_metrics([
                {"actual_label": r["actual_label"],
                 "score": r["score_training"],
                 "label": r["label_training"]}
                for r in subset_rows()
            ]),
        },
    }

    pixel_metrics_block = {}
    for scope, split in (("validation", "validation"), ("all", None)):
        block = {}
        for path_key, mask_key in ((PATH_A, "export"), (PATH_B, "training")):
            tp = fp = fn = tn = 0
            for row, sample in zip(rows, samples):
                if split is not None and sample[2] != split:
                    continue
                tp += row[f"tp_{mask_key}"]
                fp += row[f"fp_{mask_key}"]
                fn += row[f"fn_{mask_key}"]
                tn += row[f"tn_{mask_key}"]
            block[path_key] = pixel_metrics(tp, fp, fn, tn)
        pixel_metrics_block[scope] = block

    # --- Score comparison -------------------------------------------------
    scores_a = [r["score_export"] for r in rows]
    scores_b = [r["score_training"] for r in rows]
    abs_diffs = [abs(b - a) for a, b in zip(scores_a, scores_b)]
    max_index = int(np.argmax(abs_diffs)) if abs_diffs else 0

    scores_comparison = {
        "pearson_all": safe_corr(scores_a, scores_b, "pearson"),
        "spearman_all": safe_corr(scores_a, scores_b, "spearman"),
        "mean_abs_diff": float(np.mean(abs_diffs)) if abs_diffs else None,
        "max_abs_diff": float(abs_diffs[max_index]) if abs_diffs else None,
        "max_abs_diff_image": rows[max_index]["filename"] if rows else None,
        "mean_signed_diff": (
            float(np.mean([b - a for a, b in zip(scores_a, scores_b)]))
            if rows else None
        ),
    }

    # --- Mask comparison --------------------------------------------------
    mask_comparison = {
        "native": {
            "total_pixels": total_native_pixels,
            "changed_pixels": total_native_changed,
            "changed_percent": (
                100.0 * total_native_changed / total_native_pixels
                if total_native_pixels else 0.0
            ),
            "mean_iou": float(np.mean(iou_native_values)) if iou_native_values else None,
            "mean_dice": float(np.mean(dice_native_values)) if dice_native_values else None,
            "min_iou": float(np.min(iou_native_values)) if iou_native_values else None,
        },
        "original": {
            "total_pixels": total_original_pixels,
            "changed_pixels": total_original_changed,
            "changed_percent": (
                100.0 * total_original_changed / total_original_pixels
                if total_original_pixels else 0.0
            ),
        },
        "images_with_any_change": images_with_any_change,
        "mean_iou_native": (
            float(np.mean(iou_native_values)) if iou_native_values else None
        ),
        "mean_dice_native": (
            float(np.mean(dice_native_values)) if dice_native_values else None
        ),
    }

    # --- Per-category -----------------------------------------------------
    per_category = {}
    for category in CATEGORIES:
        cat_rows = subset_rows(category=category)
        cat_val_rows = subset_rows(split="validation", category=category)
        if not cat_rows:
            continue

        a_scores = [r["score_export"] for r in cat_rows]
        b_scores = [r["score_training"] for r in cat_rows]
        diffs = [abs(b - a) for a, b in zip(a_scores, b_scores)]

        tp_a = fp_a = fn_a = tn_a = 0
        tp_b = fp_b = fn_b = tn_b = 0
        for row, sample in zip(rows, samples):
            if sample[0] != category or sample[2] != "validation":
                continue
            tp_a += row["tp_export"]; fp_a += row["fp_export"]
            fn_a += row["fn_export"]; tn_a += row["tn_export"]
            tp_b += row["tp_training"]; fp_b += row["fp_training"]
            fn_b += row["fn_training"]; tn_b += row["tn_training"]

        gt_iou_a_values = [
            r["gt_iou_export"] for r in cat_rows
            if r["gt_iou_export"] is not None
        ]
        gt_iou_b_values = [
            r["gt_iou_training"] for r in cat_rows
            if r["gt_iou_training"] is not None
        ]

        per_category[category] = {
            "n": len(cat_rows),
            "n_validation": len(cat_val_rows),
            "mean_score_export": float(np.mean(a_scores)),
            "mean_score_training": float(np.mean(b_scores)),
            "mean_abs_score_diff": float(np.mean(diffs)),
            "max_abs_score_diff": float(np.max(diffs)),
            "pearson": safe_corr(a_scores, b_scores, "pearson"),
            "label_changes": sum(r["label_changed"] for r in cat_rows),
            "mask_changed_percent_mean": float(np.mean([
                r["mask_changed_percent_native"] for r in cat_rows
            ])),
            "mask_changed_percent_max": float(np.max([
                r["mask_changed_percent_native"] for r in cat_rows
            ])),
            "mask_iou_mean": float(np.mean([
                r["mask_iou_export_vs_training"] for r in cat_rows
            ])),
            "gt_iou_mean_export": (
                float(np.mean(gt_iou_a_values)) if gt_iou_a_values else None
            ),
            "gt_iou_mean_training": (
                float(np.mean(gt_iou_b_values)) if gt_iou_b_values else None
            ),
            "pixel_metrics_validation": {
                PATH_A: pixel_metrics(tp_a, fp_a, fn_a, tn_a),
                PATH_B: pixel_metrics(tp_b, fp_b, fn_b, tn_b),
            },
            "image_metrics_validation": {
                PATH_A: image_metrics([
                    {"actual_label": r["actual_label"],
                     "score": r["score_export"],
                     "label": r["label_export"]}
                    for r in cat_val_rows
                ]),
                PATH_B: image_metrics([
                    {"actual_label": r["actual_label"],
                     "score": r["score_training"],
                     "label": r["label_training"]}
                    for r in cat_val_rows
                ]),
            },
        }

    # --- Baseline metric parity (path A vs previous baseline run) --------
    baseline_metrics = load_baseline_metrics()
    baseline_metric_deltas = None
    if baseline_metrics is not None and not args.limit:
        baseline_image = baseline_metrics["image_metrics"]
        baseline_pixel = baseline_metrics["pixel_metrics"]
        export_image = image_metrics_block["validation"][PATH_A]
        export_pixel = pixel_metrics_block["validation"][PATH_A]
        baseline_metric_deltas = {}
        for key in (
            "image_auroc",
            "image_average_precision",
            "image_f1",
            "image_precision",
            "image_recall",
        ):
            baseline_metric_deltas[key] = {
                "baseline": baseline_image[key],
                "export_path": export_image[key],
                "abs_diff": abs(export_image[key] - baseline_image[key]),
            }
        for key in ("precision", "recall", "f1"):
            baseline_metric_deltas[f"pixel_{key}"] = {
                "baseline": baseline_pixel[key],
                "export_path": export_pixel[key],
                "abs_diff": abs(export_pixel[key] - baseline_pixel[key]),
            }

    # --- Interpretation text (data-driven, computed from this run) --------
    image_val_a = image_metrics_block["validation"][PATH_A]
    image_val_b = image_metrics_block["validation"][PATH_B]
    pixel_val_a = pixel_metrics_block["validation"][PATH_A]
    pixel_val_b = pixel_metrics_block["validation"][PATH_B]

    present_categories = [c for c in CATEGORIES if c in per_category]
    largest_category = max(
        present_categories,
        key=lambda c: per_category[c]["mean_abs_score_diff"],
    )
    largest_mask_category = max(
        present_categories,
        key=lambda c: per_category[c]["mask_changed_percent_mean"],
    )

    auroc_delta = (
        image_val_b["image_auroc"] - image_val_a["image_auroc"]
        if image_val_a["image_auroc"] is not None
        and image_val_b["image_auroc"] is not None else None
    )
    image_f1_delta = (
        image_val_b["image_f1"] - image_val_a["image_f1"]
        if image_val_a["image_f1"] is not None
        and image_val_b["image_f1"] is not None else None
    )
    pixel_f1_delta = pixel_val_b["f1"] - pixel_val_a["f1"]

    limitations = [
        "Single checkpoint, single dataset (MVTec AD screw), single "
        "per-category 70/30 split; results may not generalize.",
        "The two paths differ only in the Resize antialias flag, so the "
        "experiment isolates that one factor and says nothing about other "
        "preprocessing choices (color space, JPEG artifacts, lens profiles).",
        "Metrics are computed on the calibration-era thresholds stored in "
        "the checkpoint; no threshold was refitted for either path, which is "
        "intentional (same checkpoint) but means each path is judged with "
        "calibration fitted under the training transform.",
        "Mask agreement is measured on binary thresholded masks; small "
        "score shifts near the threshold can flip many pixels without "
        "indicating a large change in the underlying anomaly map.",
        "Development-only evaluation on MVTec AD test images; not "
        "independent factory validation or a production guarantee.",
    ]

    recommendation = (
        "Path A (the checkpoint export transform, antialias=False) is the "
        "transform the deployed model actually applies: `model(tensor)` -> "
        "`AnomalibModule.forward()` -> `pre_processor.forward()` -> "
        "`export_transform`, and both the backend service and the existing "
        "six-category evaluator call exactly that path. Deployment should "
        "therefore keep the export transform so the served model matches "
        "its canonical inference configuration and the verified baseline. "
        "The training transform (antialias=True) was used only inside the "
        "Lightning training/validation callbacks, and the checkpoint's "
        "threshold/normalization calibration was fitted under it; if Phase "
        "One shows a material metric gap, the correct fix is to refit the "
        "post-processor calibration under the export transform (or retrain "
        "with the export transform), not to silently switch the deployment "
        "transform."
    )

    interpretation = (
        f"On the identical validation split "
        f"({image_metrics_block['validation'][PATH_A]['n']} images), "
        f"switching from the export transform (antialias=False) to the "
        f"training transform (antialias=True) changed image AUROC by "
        f"{fmt(auroc_delta)} (A={fmt(image_val_a['image_auroc'])}, "
        f"B={fmt(image_val_b['image_auroc'])}), image F1 by "
        f"{fmt(image_f1_delta)} "
        f"(A={fmt(image_val_a['image_f1'])}, "
        f"B={fmt(image_val_b['image_f1'])}) and pixel F1 by "
        f"{fmt(pixel_f1_delta)} (A={fmt(pixel_val_a['f1'])}, "
        f"B={fmt(pixel_val_b['f1'])}). "
        f"{len(label_changes)} of {len(rows)} image-level classifications "
        f"changed between the paths. The largest mean score shift occurred "
        f"in category `{largest_category}` "
        f"(mean |diff| {fmt(per_category[largest_category]['mean_abs_score_diff'], 6)}); "
        f"the largest mask pixel change occurred in `{largest_mask_category}` "
        f"(mean {fmt(per_category[largest_mask_category]['mask_changed_percent_mean'], 4)}% "
        f"of native pixels). The two paths' predicted masks differ on "
        f"{fmt(mask_comparison['native']['changed_percent'], 4)}% of all "
        f"native pixels (mean IoU {fmt(mask_comparison['mean_iou_native'])})."
    )

    summary = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": str(DEVICE),
        "device_name": (
            torch.cuda.get_device_name(0)
            if DEVICE.type == "cuda" else "cpu"
        ),
        "peak_gpu_memory_mb": (
            round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
            if DEVICE.type == "cuda" else None
        ),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "anomalib": anomalib.__version__,
            "numpy": np.__version__,
        },
        "checkpoint": str(CHECKPOINT),
        "dataset": str(DATASET),
        "categories": CATEGORIES,
        "total_images": len(rows),
        "calibration_images": sum(s[2] == "calibration" for s in samples),
        "validation_images": sum(s[2] == "validation" for s in samples),
        "split": "Per-category 70/30, random_state=42 "
                 "(identical to evaluate_six_categories.py)",
        "paths": PATH_DESCRIPTIONS,
        "transforms": transforms_info,
        "transform_verification": verification,
        "transform_swap_restored": swap_restored,
        "determinism_check": {
            "score_abs_diff_on_rerun": determinism_score_diff,
            "mask_changed_pixels_on_rerun": determinism_mask_diff,
        },
        "baseline_parity": parity,
        "baseline_metric_deltas": baseline_metric_deltas,
        "image_metrics": image_metrics_block,
        "pixel_metrics": pixel_metrics_block,
        "score_comparison": scores_comparison,
        "mask_comparison": mask_comparison,
        "label_change_count": len(label_changes),
        "label_changes": label_changes,
        "per_category": per_category,
        "interpretation": interpretation,
        "limitations": limitations,
        "recommendation": recommendation,
        "note": (
            "Development-only experiment using MVTec AD screw test images. "
            "The checkpoint and all previous runs were treated as read-only. "
            "Not independent factory validation or a production guarantee."
        ),
    }

    if args.no_write:
        print("\n--no-write: skipping output files.")
        print(json.dumps({
            "image_metrics_validation": image_metrics_block["validation"],
            "pixel_metrics_validation": pixel_metrics_block["validation"],
            "score_comparison": scores_comparison,
            "mask_comparison": {
                "native": mask_comparison["native"],
                "original": mask_comparison["original"],
                "images_with_any_change": mask_comparison["images_with_any_change"],
            },
            "label_change_count": len(label_changes),
            "determinism_check": summary["determinism_check"],
        }, indent=2, default=str))
        return

    # --- Write outputs (new timestamped directory only) -------------------
    csv_path = output / "preprocessing_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary_path = output / "preprocessing_comparison_summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, default=str)

    report_path = output / "preprocessing_comparison_report.md"
    report = build_report(summary)
    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    print("\n========== PREPROCESSING COMPARISON COMPLETE ==========")
    print(f"Images compared: {len(rows)}")
    print(
        "Image metrics (validation):"
    )
    print(json.dumps(image_metrics_block["validation"], indent=2))
    print("Pixel metrics (validation):")
    print(json.dumps(pixel_metrics_block["validation"], indent=2))
    print("Score comparison:")
    print(json.dumps(scores_comparison, indent=2))
    print(f"Label changes: {len(label_changes)}")
    print(f"Transform restored: {swap_restored}")
    print("\nCSV:", csv_path)
    print("Summary:", summary_path)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
