
from pathlib import Path
import csv
import json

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

DATASET = ROOT / "datasets" / "MVTecAD" / "screw"

CHECKPOINT = (
    ROOT / "models" / "checkpoints" / "patchcore_screw"
    / "Patchcore" / "MVTecAD" / "screw" / "latest"
    / "weights" / "lightning" / "model.ckpt"
)

OUTPUT = ROOT / "outputs" / "evaluation"
OUTPUT.mkdir(parents=True, exist_ok=True)

DEVELOPMENT_CATEGORIES = [
    "good",
    "manipulated_front",
    "scratch_head",
    "scratch_neck",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_images(folder):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )


def prepare_split():
    records = []

    for category in DEVELOPMENT_CATEGORIES:
        folder = DATASET / "test" / category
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


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint missing: {CHECKPOINT}")

    print("Loading PatchCore checkpoint...")
    print("Device:", DEVICE)

    model = Patchcore.load_from_checkpoint(
        str(CHECKPOINT),
        map_location="cpu",
    )

    model.eval()
    model.to(DEVICE)

    records = prepare_split()

    print("Development images:", len(records))
    print("Running inference...")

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

        predicted_mask = (
            predicted_mask > 0
        ).astype(np.uint8)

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
            tp = int(np.logical_and(
                predicted_mask == 1,
                ground_truth == 1,
            ).sum())

            fp = int(np.logical_and(
                predicted_mask == 1,
                ground_truth == 0,
            ).sum())

            fn = int(np.logical_and(
                predicted_mask == 0,
                ground_truth == 1,
            ).sum())

            tn = int(np.logical_and(
                predicted_mask == 0,
                ground_truth == 0,
            ).sum())

            validation_tp += tp
            validation_fp += fp
            validation_fn += fn
            validation_tn += tn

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
            f"score={score:.4f} "
            f"split={split}"
        )

    csv_path = OUTPUT / "baseline_development.csv"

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

    summary = {
        "device": str(DEVICE),
        "development_categories": DEVELOPMENT_CATEGORIES,
        "unseen_categories_excluded": [
            "thread_side",
            "thread_top",
        ],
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
        "note": (
            "Development-only validation. "
            "Not an unseen-defect or factory-performance result."
        ),
    }

    summary_path = OUTPUT / "baseline_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========== BASELINE RESULTS ==========")
    print(json.dumps(summary, indent=4))
    print("\nCSV:", csv_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
