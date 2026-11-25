
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch
from PIL import Image

from anomalib.models import Patchcore

from backend.app.services.confidence_service import (
    estimate_anomaly_probability,
)
from backend.app.services.severity_service import (
    estimate_severity,
)
from backend.app.services.distribution_shift_service import (
    detect_distribution_shift,
)
from backend.app.services.review_service import (
    classify_inspection,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_PATH = (
    PROJECT_ROOT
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
)

HEATMAP_DIR = PROJECT_ROOT / "outputs" / "heatmaps"


class AnomalyModelService:

    def __init__(self):
        self.model = None

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def load_model(self):
        if self.model is not None:
            return

        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(
                f"PatchCore checkpoint not found: {CHECKPOINT_PATH}"
            )

        self.model = Patchcore.load_from_checkpoint(
            str(CHECKPOINT_PATH),
            map_location="cpu",
        )

        self.model.eval()
        self.model.to(self.device)

        print(
            f"PROMETHEUS-X PatchCore loaded on {self.device}"
        )

    def predict(self, image: Image.Image):

        self.load_model()

        image = image.convert("RGB")
        original = np.array(image)

        array = original.astype(np.float32) / 255.0

        tensor = torch.from_numpy(array)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(self.device)

        with torch.inference_mode():
            prediction = self.model(tensor)

        score = float(
            prediction.pred_score.detach()
            .cpu()
            .flatten()[0]
            .item()
        )

        is_anomaly = bool(
            prediction.pred_label.detach()
            .cpu()
            .flatten()[0]
            .item()
        )

        anomaly_map = (
            prediction.anomaly_map.detach()
            .cpu()
            .squeeze()
            .numpy()
        )

        mask = (
            prediction.pred_mask.detach()
            .cpu()
            .squeeze()
            .numpy()
            .astype(np.uint8)
        )

        height, width = original.shape[:2]

        # Resize anomaly map to original image dimensions.
        anomaly_map = cv2.resize(
            anomaly_map.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )

        # Resize binary mask to original image dimensions.
        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

        # Generate anomaly heatmap.
        heatmap_uint8 = (
            np.clip(anomaly_map, 0, 1) * 255
        ).astype(np.uint8)

        heatmap = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET,
        )

        # Convert original RGB image to BGR for OpenCV.
        original_bgr = cv2.cvtColor(
            original,
            cv2.COLOR_RGB2BGR,
        )

        # Generate heatmap overlay.
        overlay = cv2.addWeighted(
            original_bgr,
            0.55,
            heatmap,
            0.45,
            0,
        )

        # Generate binary segmentation mask.
        mask_image = mask * 255

        # Prepare output directory.
        HEATMAP_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Generate one common ID for all inspection images.
        inspection_id = str(uuid4())

        original_name = f"{inspection_id}_original.png"
        heatmap_name = f"{inspection_id}_heatmap.png"
        overlay_name = f"{inspection_id}_overlay.png"
        mask_name = f"{inspection_id}_mask.png"

        # Save original uploaded image.
        original_path = HEATMAP_DIR / original_name
        image.save(original_path, format="PNG")

        # Save generated visualization images.
        heatmap_saved = cv2.imwrite(
            str(HEATMAP_DIR / heatmap_name),
            heatmap,
        )

        overlay_saved = cv2.imwrite(
            str(HEATMAP_DIR / overlay_name),
            overlay,
        )

        mask_saved = cv2.imwrite(
            str(HEATMAP_DIR / mask_name),
            mask_image,
        )

        if not all((
            original_path.is_file(),
            heatmap_saved,
            overlay_saved,
            mask_saved,
        )):
            raise OSError(
                "One or more inspection images could not be saved"
            )

        # Estimate anomaly severity.
        severity = estimate_severity(
            anomaly_map,
            mask,
        )

        affected_area = severity["affected_area_percent"]

        # Estimate anomaly probability.
        anomaly_probability = estimate_anomaly_probability(
            score
        )

        # Detect image-condition distribution shift.
        distribution_shift = detect_distribution_shift(
            image
        )

        # Determine whether human review is required.
        review = classify_inspection(
            score,
            distribution_shift,
        )

        return {
            "inspection_id": inspection_id,
            "model_status": "loaded",

            "anomaly_score": score,
            "calibrated_anomaly_probability": anomaly_probability,
            "is_anomaly": is_anomaly,

            "distribution_shift": distribution_shift,
            "review": review,

            "affected_area_percent": round(
                affected_area,
                2,
            ),

            "severity": severity,

            # Image filenames for the frontend.
            "original": original_name,
            "heatmap": heatmap_name,
            "overlay": overlay_name,
            "mask": mask_name,

            "image_width": width,
            "image_height": height,
        }


anomaly_model = AnomalyModelService()
