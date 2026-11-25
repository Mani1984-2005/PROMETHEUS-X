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

### 3. Start the backend

```powershell
$env:PROMETHEUS_SESSION_SECRET = python -c "import secrets; print(secrets.token_urlsafe(48))"
uvicorn backend.app.main:app --reload
```

Backend: http://127.0.0.1:8000

### 4. Start the frontend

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
