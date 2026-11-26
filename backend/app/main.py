import os
from pathlib import Path

# Use the operating system trust store when available. This keeps Google
# OAuth token verification working on machines with antivirus/proxy TLS
# interception (for example Avast Web Shield on Windows).
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.sessions import SessionMiddleware

from backend.app.api.routes import router
from backend.app.services.model_service import anomaly_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


app = FastAPI(
    title="PROMETHEUS-X",
    description="Open-Set Industrial Anomaly Detection System",
    version="1.0.0"
)

# Signed application session for local development
SESSION_SECRET = os.environ.get("PROMETHEUS_SESSION_SECRET")

if not SESSION_SECRET:
    raise RuntimeError("PROMETHEUS_SESSION_SECRET is not configured")

app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    session_cookie="prometheus_session",
    max_age=28800,
    same_site="lax",
    https_only=False,
)
# Register API routes.
app.include_router(router)


@app.get("/")
def root():
    return {
        "project": "PROMETHEUS-X",
        "message": "Industrial Anomaly Detection API is running"
    }


@app.get("/health")
def health():
    cuda_available = torch.cuda.is_available()

    return {
        "status": "healthy",
        "project": "PROMETHEUS-X",
        "cuda_available": cuda_available,
        "gpu": torch.cuda.get_device_name(0) if cuda_available else None,
        "model_status": (
            "loaded" if anomaly_model.model is not None else "not_loaded"
        )
    }


# Wrap the complete app so unhandled error responses also receive CORS headers.
app = CORSMiddleware(
    app=app,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
