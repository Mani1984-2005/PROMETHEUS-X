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
    confusion_matrix,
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

# Frozen threshold from development calibration.
FIXED_THRESHOLD = 0.5816643238067627

UNSEEN_CATEGORIES = ["thread_side", "thread_top"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_images(folder):
    if not folder.exists():
        raise FileNotFoundError(f"Dataset folder missing: {folder}")

    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )


def prepare_records():
    good_images = get_images(DATASET / "test" / "good")

    # Reproduce the original baseline split.
    _, good_validation = train_test_split(
        good_images,
        test_size=0.30,
        random_state=42,
    )

    records = [
        ("good", path, 0)
        for path in good_validation
    ]

    for category in UNSEEN_CATEGORIES:
        images = get_images(DATASET / "test" / category)

        records.extend(
            (category, path, 1)
            for path in images
        )

    return records


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Checkpoint missing: {CHECKPOINT}"
        )

    print("PROMETHEUS-X OPEN-SET EVALUATION")
    print("Device:", DEVICE)
    print("Frozen threshold:", FIXED_THRESHOLD)

    model = Patchcore.load_from_checkpoint(
        str(CHECKPOINT),
        map_location="cpu",
    )

    model.eval()
    model.to(DEVICE)

    records = prepare_records()

    print("Total evaluation images:", len(records))
    print("Running inference...")

    rows = []

    for index, (category, path, actual_label) in enumerate(
        records, 1
    ):
        with Image.open(path) as source:
            image = source.convert("RGB")
            original = np.array(image)

        array = original.astype(np.float32) / 255.0

        tensor = torch.from_numpy(array)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(DEVICE)

        with torch.inference_mode():
            prediction = model(tensor)

        score = float(
            prediction.pred_score.detach()
            .cpu().flatten()[0].item()
        )

        # Use the frozen development threshold.
        predicted_label = int(score >= FIXED_THRESHOLD)

        rows.append({
            "filename": path.name,
            "category": category,
            "actual_label": actual_label,
            "anomaly_score": score,
            "fixed_threshold": FIXED_THRESHOLD,
            "predicted_label": predicted_label,
            "correct": int(predicted_label == actual_label),
        })

        print(
            f"[{index}/{len(records)}] "
            f"{category}/{path.name} "
            f"score={score:.4f} "
            f"predicted={predicted_label}"
        )

    actual = [row["actual_label"] for row in rows]
    scores = [row["anomaly_score"] for row in rows]
    predictions = [row["predicted_label"] for row in rows]

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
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
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_negative": int(tn),
    }

    category_metrics = {}

    for category in ["good"] + UNSEEN_CATEGORIES:
        category_rows = [
            row for row in rows
            if row["category"] == category
        ]

        detected = sum(
            row["predicted_label"] == 1
            for row in category_rows
        )

        category_metrics[category] = {
            "images": len(category_rows),
            "detected_as_anomaly": detected,
            "detection_rate": (
                detected / len(category_rows)
                if category_rows else 0.0
            ),
            "mean_anomaly_score": (
                float(np.mean([
                    row["anomaly_score"]
                    for row in category_rows
                ]))
                if category_rows else 0.0
            ),
        }

    summary = {
        "experiment": "Open-set unseen defect evaluation",
        "device": str(DEVICE),
        "fixed_threshold": FIXED_THRESHOLD,
        "threshold_source": "Development calibration; not changed",
        "normal_control": "Held-out good images using baseline split",
        "unseen_categories": UNSEEN_CATEGORIES,
        "total_images": len(rows),
        "image_metrics": metrics,
        "category_metrics": category_metrics,
        "note": (
            "Evaluation on MVTec AD screw categories only. "
            "Unseen defect categories were not used for training "
            "or threshold calibration. Results do not establish "
            "generalization to all industrial defect types."
        ),
    }

    csv_path = OUTPUT / "open_set_evaluation.csv"
    summary_path = OUTPUT / "open_set_summary.json"

    with open(
        csv_path, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(rows)

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========== OPEN-SET RESULTS ==========")
    print(json.dumps(summary, indent=4))
    print("\nCSV:", csv_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
