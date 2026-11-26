# PROMETHEUS-X

AI-powered industrial visual anomaly detection for manufacturing quality inspection.

PROMETHEUS-X uses computer vision and PatchCore to identify anomalous regions in product images, generate anomaly heatmaps, and support inspection workflows.

## Technology Stack

| Component | Technology |
|---|---|
| Anomaly detection | PatchCore |
| ML framework | PyTorch |
| Anomaly detection framework | Anomalib |
| Image processing | OpenCV |
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Model category | MVTec AD - Screw |

## Current Model Scope

The currently trained model is for the **screw** category only.

It uses a pretrained WideResNet50_2 backbone and PatchCore feature extraction.

Reported evaluation results:

| Metric | Score |
|---|---:|
| Image AUROC | 0.97069 |
| Image F1 | 0.95397 |
| Pixel AUROC | 0.98904 |
| Pixel F1 | 0.37741 |

These are evaluation results, not a guarantee of performance on every manufacturing dataset.

## Project Structure

```text
PROMETHEUS-X/
├── backend/          # FastAPI backend and services
├── frontend/         # Web application
├── models/           # Trained model checkpoints
├── tools/            # Evaluation and calibration scripts
├── requirements.txt  # Python dependencies
├── .gitignore
├── .gitattributes
└── README.md
```

Datasets, generated inspection outputs, and the Python virtual environment are maintained locally and are not included in this repository.

## Requirements

- Python 3.11
- Git
- Git LFS
- NVIDIA GPU recommended for accelerated model inference

## Local Setup

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The PyTorch CUDA wheel index is configured in the requirements file. Check PyTorch compatibility with your GPU and CUDA environment if installation needs adjustment.

### 3. Generate or provision the anomaly-probability calibrator

The backend requires
`outputs\evaluation\confidence_calibrator_candidate.joblib`. It does not
silently fall back to uncalibrated predictions. This generated artifact is
ignored by Git and must be generated locally or provisioned from a reviewed,
compatible artifact; do not commit it.

To generate it from the MVTec AD screw dataset, obtain the dataset separately
and point `PROMETHEUS_DATASET_DIR` at its `screw` directory. The directory
must contain the MVTec `test` images and `ground_truth` masks:

```powershell
$env:PROMETHEUS_DATASET_DIR = "D:\datasets\MVTecAD\screw"
python tools\evaluate_six_categories.py --dataset $env:PROMETHEUS_DATASET_DIR
$run = Get-ChildItem outputs\experiments\six_category -Directory -Filter "run_*" |
    Sort-Object Name -Descending |
    Select-Object -First 1
$csv = Join-Path $run.FullName "six_category_results.csv"
python tools\calibrate_confidence.py --input $csv
```

The evaluation command writes a new timestamped run under `outputs`; it does
not modify the dataset or checkpoint. Its CSV supplies labeled anomaly scores.
The calibration CSV must contain `split` (`calibration` or `validation`),
`actual_label` (0 normal, 1 anomaly), and `anomaly_score` columns. It must also
identify samples with either `sample_id` or the pair `category` and `filename`.
Sample identifiers must be unique across both partitions. Scores must be in
`[0, 1]`; calibration requires at least 100 rows and 20 rows per class, while
validation requires at least two rows and one row per class. Use representative,
disjoint partitions and a suitably sized validation set; the script's minimums
do not establish production-grade calibration.

The tool selects Platt or isotonic scaling using calibration-only
cross-validation and evaluates the candidate on the separate validation
partition. A local baseline calibrator is compared when present; it is
optional. To compare against a separately provisioned baseline, pass
`--baseline-calibrator <path>`. Without one, the report marks the baseline
comparison as omitted. The candidate and report are written to
`outputs\evaluation\confidence_calibrator_candidate.joblib` and
`outputs\evaluation\confidence_calibration_report.json`. Existing outputs are
never overwritten; move a previous generated artifact out of these paths
before intentionally producing a new candidate.

Alternatively, provision a reviewed candidate artifact without committing it:

```powershell
New-Item -ItemType Directory -Force outputs\evaluation | Out-Null
Copy-Item "<reviewed-candidate-path>" `
    outputs\evaluation\confidence_calibrator_candidate.joblib
```

The calibrated probability does not replace `is_anomaly`; disagreement with
the checkpoint class is sent for human review. MVTec-derived probabilities
remain development estimates and are not a substitute for independent
factory-data validation.

### Evaluation tool paths

Both `tools\evaluate_six_categories.py` and
`tools\compare_preprocessing_paths.py` default to the dataset at
`datasets\MVTecAD\screw` within this checkout and the checkpoint stored under
`models\checkpoints\patchcore_screw\`. Override paths with `--dataset`,
`--checkpoint`, and `--output-root`, or set `PROMETHEUS_DATASET_DIR` and
`PROMETHEUS_PATCHCORE_CHECKPOINT`. Each tool writes new timestamped output
directories under `outputs` by default. The preprocessing comparison accepts
`--baseline-run`; otherwise, it uses the latest available six-category run
under `outputs\experiments\six_category` when one exists. These tools are
development utilities and do not alter the checkpoint or source dataset.

### 4. Start the backend

```powershell
$env:PROMETHEUS_SESSION_SECRET = python -c "import secrets; print(secrets.token_urlsafe(48))"
uvicorn backend.app.main:app --reload
```

Backend: http://127.0.0.1:8000

### 5. Start the frontend

Open another terminal:

```powershell
cd frontend
python -m http.server 5500
```

Frontend: http://127.0.0.1:5500

Login: http://127.0.0.1:5500/login.html

Dashboard: http://127.0.0.1:5500/index.html

## Model Checkpoint

The trained PatchCore checkpoint is stored under:

`models/checkpoints/patchcore_screw/`

Git LFS is used to track large `.ckpt` files.

The MVTec AD dataset is not included. Obtain the dataset separately and follow its applicable terms.

## Important Notes

- The currently trained model supports the screw category.
- Other category options in the interface should not be interpreted as proof of trained model support.
- Do not commit credentials, `.env` files, private inspection images, or sensitive user data.
- Evaluation results depend on the dataset and evaluation procedure.

## Project Status

PROMETHEUS-X is an ongoing development project. Features and model capabilities may evolve.

---
