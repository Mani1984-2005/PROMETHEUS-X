# PatchCore Inference and Visualization Validation

Validation date: 2026-11-26
Scope: `E:\PROMETHEUS-X-REDESIGN` only

## Summary

The current heatmap, binary mask, and defect overlay are semantically distinct and spatially aligned. The saved normal sample has an empty predicted mask and an overlay pixel-identical to the original. The saved defect sample colors only the pixels selected by Anomalib's predicted mask. The fixed 0–1 visualization scale does not clip either sample. No visualization or model-service implementation change was justified by these checks.

The deployed preprocessing path is the checkpoint's export transform: bilinear resize to 256 × 256 with antialias disabled, followed by ImageNet normalization. The checkpoint's training transform has antialias enabled. An existing controlled comparison found materially different scores and masks between these paths; the deployed path was left unchanged because changing it would alter checkpoint decisions and calibration behavior.

The checkpoint itself was not changed. No existing upload, history record, calibration artifact, or experiment output was overwritten.

## Pipeline findings

1. The upload route validates and EXIF-corrects the image, converts it to RGB, and calls PatchCore on that in-memory image. It separately stores a JPEG; the stored JPEG is not the exact inference input.
2. `AnomalyModelService.predict` converts RGB pixels to float32 `[0, 1]`, then calls `model(tensor)`.
3. Anomalib's `AnomalibModule.forward` applies the configured preprocessor, model, and postprocessor. The loaded checkpoint exposes:
   - Runtime/export transform: bilinear `Resize(256, 256)`, antialias `False`, then ImageNet normalization.
   - Training transform: bilinear `Resize(256, 256)`, antialias `True`, then ImageNet normalization.
   The deployed `model(tensor)` call uses the export transform; it does not manually resize or normalize a second time in the service.
4. Visualization uses `prediction.anomaly_map`, the postprocessed map returned by Anomalib, not an uncalibrated PatchCore distance map. It is inspected before display resizing, resized continuously with bilinear interpolation, then colorized on a fixed `[0, 1]` scale using OpenCV JET. Values outside that range are clipped for display only; the raw map diagnostics remain available.
5. `prediction.pred_mask` supplies the Anomalib-postprocessed binary mask. It is resized using nearest-neighbor interpolation and is used for the saved mask, overlay region, and affected-area calculation. The continuous map remains available separately as the heatmap.
6. The overlay blends heatmap color only inside the predicted mask. Outside it, pixels remain identical to the saved original. Severity is a heuristic based on masked anomaly intensity and affected area; it is not a physical-damage measurement.

### Scale and color interpretation

The fixed display scale is 0–1. JET maps low values to blue, intermediate values through cyan/green, and high values to yellow/red. This means low-level continuous-map variation can color a broad area of the heatmap even when the binary mask is empty. That coloring does not mean the whole image is defective; the overlay and binary mask encode the predicted regions. The heatmap has no embedded colorbar, so its scale and interpretation are documented here and in the inference diagnostics.

## Real-checkpoint sample comparison

The real-checkpoint integration test used the existing saved original PNGs, preserving the exact inputs used by the recorded inspections. It wrote generated outputs only to pytest's temporary directory.

| Recorded sample | Device | Image score | Anomalib label | Raw map dimensions | Raw map min–max | p50 / p90 / p99 | Mask pixels | Affected area | Output dimensions |
|---|---|---:|---|---|---|---|---:|---:|---|
| Normal (`04201015-bf0c-4d99-ae35-45f4ae33d0b2`) | CUDA | 0.4997400641 | normal | 256 × 256 | 0.038348–0.363167 | 0.190265 / 0.256600 / 0.325307 | 0 | 0.00% | all 1024 × 1024 |
| Defect (`4389f709-74dd-4bf1-afa6-116c6b0d45f4`) | CUDA | 0.6974095106 | anomaly | 256 × 256 | 0.000000–0.524711 | 0.221170 / 0.304119 / 0.416177 | 1,584 | 0.15% | all 1024 × 1024 |

Neither map had pixels clipped by the fixed display scale. The overlay changed zero pixels for the normal sample and exactly the 1,584 mask pixels for the defect sample; there were no changed pixels outside either mask. All four saved images shared the original dimensions.

The normal sample also ran on CPU: score `0.4998984039`, normal label, 0.00% affected area. The small score difference from CUDA did not change its label in this run.

Replaying the stored upload JPEG instead of the saved original PNG produced a score of `0.5044170022` and an anomalous label for the borderline normal example. This is consistent with JPEG recompression changing pixels: the route performs inference on the original in-memory image before writing the JPEG. Therefore the UUID upload JPEG is not an exact replay fixture; the saved original PNG is.

These two recorded examples are a pipeline check, not an independent accuracy evaluation. Their labels are not treated here as ground-truth dataset labels.

## Preprocessing comparison already present in the workspace

The existing read-only experiment at [preprocessing_comparison_report.md](outputs/experiments/preprocessing_parity/run_20261126_073904/preprocessing_comparison_report.md) compared both checkpoint transforms on 160 MVTec AD screw samples: 109 calibration and 51 validation samples. It was not rerun or overwritten for this report.

| Validation metric | Export transform (antialias off) | Training transform (antialias on) |
|---|---:|---:|
| Image AUROC | 0.9798 | 0.9919 |
| Image average precision | 0.9933 | 0.9972 |
| Image precision | 0.7917 | 0.9744 |
| Image recall | 1.0000 | 1.0000 |
| Image F1 | 0.8837 | 0.9870 |
| Pixel precision | 0.2394 | 0.3482 |
| Pixel recall | 0.5651 | 0.3924 |
| Pixel F1 | 0.3363 | 0.3690 |

Across all 160 images, 27 image-level labels changed between paths; the predicted masks differed on 0.4066% of native pixels in aggregate (mean IoU 0.5695). The comparison used the same checkpoint thresholds for both paths; it did not recalibrate either path. This is a development evaluation on MVTec AD, not independent factory validation. The results show a tradeoff: the training transform scored better on the listed image metrics and pixel F1, but had lower pixel recall. No preprocessing switch or calibration change was made.

## Tests and runtime checks

- `python -m pytest -q -s tests/test_visualization_service.py tests/test_model_service_pipeline.py tests/test_patchcore_real_inference.py` with `PROMETHEUS_RUN_PATCHCORE_INTEGRATION=1`: **16 passed**. This included actual checkpoint loading, CUDA inference on both saved inputs, CPU inference on the normal input, dimensions, mask, overlay, preprocessing, and score checks.
- `python -m pytest -q`: **30 passed, 1 skipped**. The real-checkpoint test is opt-in and was separately run as above.
- Live `GET http://127.0.0.1:8000/health`: **HTTP 200**, status healthy, CUDA available, NVIDIA GeForce RTX 4060 Laptop GPU. Health currently reports `model_status: not_loaded`; the endpoint is lazy-loaded. The separate real-checkpoint test loaded the checkpoint and performed inference on CUDA.
- Pytest emitted two upstream deprecation warnings from `timm` and Anomalib; no test failures resulted.
- No accuracy claim is made from the two examples. The existing split metrics above are reported as an existing experiment, not as a new model improvement or production guarantee.

## Files changed for this assignment

- `tests/test_visualization_service.py` — added malformed-map and non-finite-mask tests, and a continuous-map resize regression test.
- `tests/test_patchcore_real_inference.py` — added an opt-in real-checkpoint integration test. It uses existing saved original images and writes only under pytest's temporary directory.
- `PATCHCORE_INFERENCE_VISUALIZATION_VALIDATION.md` — this report.

The model service, checkpoint, calibration artifacts, saved uploads, history, and prior experiment outputs were not changed. Pre-existing unrelated worktree changes were preserved.

## Remaining limitations and next steps

- The continuous heatmap has no colorbar and JET is not perceptually uniform. If adding a visible legend or changing colormaps, validate the appearance with the fixed scale and both normal and defective examples; do not contrast-stretch individual images.
- Training and export preprocessing differ. If deployment is to move away from the export transform, first validate the intended path and its postprocessor calibration on disjoint labeled partitions, then verify it on independent factory data.
- The current sample comparison does not provide independent ground truth, AUROC, precision/recall, or a defensible accuracy percentage. No 70% requirement is claimed as achieved.
- Package deprecation warnings remain outside this visualization change.

## Commands

From PowerShell:

```powershell
Set-Location E:\PROMETHEUS-X-REDESIGN
uvicorn backend.app.main:app --reload
```

Run the normal suite:

```powershell
Set-Location E:\PROMETHEUS-X-REDESIGN
python -m pytest -q
```

Run the real-checkpoint integration test:

```powershell
Set-Location E:\PROMETHEUS-X-REDESIGN
$env:PROMETHEUS_RUN_PATCHCORE_INTEGRATION = '1'
python -m pytest -q -s tests/test_patchcore_real_inference.py
Remove-Item Env:\PROMETHEUS_RUN_PATCHCORE_INTEGRATION
```
