from pathlib import Path
from datetime import datetime
from collections import Counter
import argparse
import csv
import json
import os

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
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
OUTPUT_ROOT = Path(os.environ.get(
    "PROMETHEUS_SIX_CATEGORY_OUTPUT_DIR",
    str(ROOT / "outputs" / "experiments" / "six_category"),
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


def main(argv=None):
    global DATASET, CHECKPOINT, OUTPUT_ROOT

    parser = argparse.ArgumentParser(
        description="Evaluate the PatchCore screw model on MVTec AD categories."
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
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT,
        help=(
            "Directory for new timestamped results "
            "(or PROMETHEUS_SIX_CATEGORY_OUTPUT_DIR)."
        ),
    )
    args = parser.parse_args(argv)

    DATASET = args.dataset
    CHECKPOINT = args.checkpoint
    OUTPUT_ROOT = args.output_root

    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset missing: {DATASET}")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint missing: {CHECKPOINT}")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = OUTPUT_ROOT / f"run_{run_id}"
    output.mkdir(parents=True, exist_ok=False)

    print("Loading PatchCore checkpoint...")
    print("Device:", DEVICE)
    print("Dataset:", DATASET)
    print("Checkpoint:", CHECKPOINT)
    print("Output:", output)

    model = Patchcore.load_from_checkpoint(
        str(CHECKPOINT),
        map_location="cpu",
    )

    model.eval()
    model.to(DEVICE)

    records = prepare_split()

    print("\nCategories:", CATEGORIES)
    print("Total images:", len(records))
    print("Running inference...\n")

    rows = []

    validation_tp = 0
    validation_fp = 0
    validation_fn = 0
    validation_tn = 0

    for index, (category, path, split) in enumerate(records, 1):

        with Image.open(path) as source:
            image = source.convert("RGB")
            original = np.array(image)

        height, width = original.shape[:2]

        # Preserve the existing baseline preprocessing
        array = original.astype(np.float32) / 255.0
        tensor = torch.from_numpy(array)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(DEVICE)

        with torch.inference_mode():
            prediction = model(tensor)

        score = float(
            prediction.pred_score.detach().cpu().flatten()[0].item()
        )

        predicted_label = int(
            prediction.pred_label.detach().cpu().flatten()[0].item()
        )

        predicted_mask = (
            prediction.pred_mask.detach()
            .cpu()
            .squeeze()
            .numpy()
        )

        predicted_mask = (predicted_mask > 0).astype(np.uint8)

        if predicted_mask.shape != (height, width):
            mask_image = Image.fromarray(predicted_mask * 255)
            mask_image = mask_image.resize(
                (width, height),
                Image.Resampling.NEAREST,
            )
            predicted_mask = (
                np.array(mask_image) > 0
            ).astype(np.uint8)

        ground_truth = load_ground_truth(
            category,
            path,
            (width, height),
        )

        actual_label = 0 if category == "good" else 1

        predicted_area = float(predicted_mask.mean() * 100)
        actual_area = float(ground_truth.mean() * 100)

        if split == "validation":
            validation_tp += int(np.logical_and(
                predicted_mask == 1,
                ground_truth == 1,
            ).sum())

            validation_fp += int(np.logical_and(
                predicted_mask == 1,
                ground_truth == 0,
            ).sum())

            validation_fn += int(np.logical_and(
                predicted_mask == 0,
                ground_truth == 1,
            ).sum())

            validation_tn += int(np.logical_and(
                predicted_mask == 0,
                ground_truth == 0,
            ).sum())

        rows.append({
            "filename": path.name,
            "category": category,
            "split": split,
            "actual_label": actual_label,
            "anomaly_score": score,
            "model_predicted_label": predicted_label,
            "predicted_area_percent": round(predicted_area, 4),
            "ground_truth_area_percent": round(actual_area, 4),
        })

        print(
            f"[{index}/{len(records)}] "
            f"{category}/{path.name} "
            f"score={score:.4f} split={split}"
        )

    # Save CSV only inside this new run folder
    csv_path = output / "six_category_results.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    validation_rows = [
        row for row in rows if row["split"] == "validation"
    ]

    actual = [row["actual_label"] for row in validation_rows]
    scores = [row["anomaly_score"] for row in validation_rows]
    predictions = [
        row["model_predicted_label"] for row in validation_rows
    ]

    image_metrics = {
        "image_auroc": float(roc_auc_score(actual, scores)),
        "image_average_precision": float(
            average_precision_score(actual, scores)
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
    }

    pixel_precision = (
        validation_tp / (validation_tp + validation_fp)
        if validation_tp + validation_fp else 0.0
    )

    pixel_recall = (
        validation_tp / (validation_tp + validation_fn)
        if validation_tp + validation_fn else 0.0
    )

    pixel_f1 = (
        2 * pixel_precision * pixel_recall
        / (pixel_precision + pixel_recall)
        if pixel_precision + pixel_recall else 0.0
    )

    category_counts = dict(Counter(
        row["category"] for row in rows
    ))

    summary = {
        "device": str(DEVICE),
        "categories": CATEGORIES,
        "category_image_counts": category_counts,
        "total_images": len(rows),
        "calibration_images": sum(
            row["split"] == "calibration" for row in rows
        ),
        "validation_images": len(validation_rows),
        "image_metrics": image_metrics,
        "pixel_metrics": {
            "precision": pixel_precision,
            "recall": pixel_recall,
            "f1": pixel_f1,
            "tp": validation_tp,
            "fp": validation_fp,
            "fn": validation_fn,
            "tn": validation_tn,
        },
        "preprocessing": "RGB float32 scaled to [0, 1]",
        "split": "Per-category 70/30, random_state=42",
        "note": (
            "Development-only evaluation using MVTec AD screw test images. "
            "Not independent factory validation or a production guarantee."
        ),
    }

    summary_path = output / "six_category_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========== SIX-CATEGORY RESULTS ==========")
    print(json.dumps(summary, indent=4))
    print("\nCSV:", csv_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
