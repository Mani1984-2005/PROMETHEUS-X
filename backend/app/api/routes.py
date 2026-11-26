
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pathlib import Path
from io import BytesIO
from typing import Literal
from pydantic import BaseModel, Field
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests
from google.auth.exceptions import GoogleAuthError
from requests.exceptions import RequestException
import uuid

from backend.app.services.confidence_service import (
    ConfidenceCalibratorUnavailableError,
)
from backend.app.services.model_service import anomaly_model
from backend.app.services.feedback_service import save_inspection_feedback
from backend.app.services.inspection_history_service import (
    save_inspection_history,
    inspection_exists,
    get_inspection_history,
    get_inspection_statistics,
)


router = APIRouter(prefix="/api/v1", tags=["Inspection"])

PROJECT_ROOT = Path(__file__).resolve().parents[3]

UPLOAD_DIR = PROJECT_ROOT / "outputs" / "uploads"
HEATMAP_DIR = PROJECT_ROOT / "outputs" / "heatmaps"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000

# Application session authentication checker
def require_authenticated_user(request: Request):
    user = request.session.get("user")

    if not isinstance(user, dict) or not user.get("google_id"):
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Please sign in."
        )

    return user


# Operator feedback request model
class FeedbackRequest(BaseModel):
    feedback: Literal[
        "confirmed_defect",
        "false_positive",
        "confirmed_normal",
        "missed_defect",
    ]

    notes: str = Field(default="", max_length=1000)


# Image inspection endpoint
@router.post("/inspect/upload")
async def upload_image(
    request: Request,
    file: UploadFile = File(...),
    source: str = Form("laptop")
):
    require_authenticated_user(request)
    if source not in ("laptop", "phone"):
        raise HTTPException(
            status_code=400,
            detail="Source must be laptop or phone"
        )

    contents = await file.read(MAX_FILE_SIZE + 1)

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum image size is 10 MB"
        )

    try:
        with Image.open(BytesIO(contents)) as check:
            if check.format not in ("JPEG", "PNG", "WEBP"):
                raise HTTPException(
                    status_code=415,
                    detail="Unsupported image format"
                )

            if check.width * check.height > MAX_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions too large"
                )

            check.verify()

        with Image.open(BytesIO(contents)) as uploaded:
            image = ImageOps.exif_transpose(uploaded).convert("RGB")

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid or unreadable image"
        )

    image_id = str(uuid.uuid4())
    saved_path = UPLOAD_DIR / f"{image_id}.jpg"

    image.save(saved_path, format="JPEG", quality=95)

    # Run actual PatchCore inference.
    try:
        result = anomaly_model.predict(image)
    except ConfidenceCalibratorUnavailableError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error
    result["source"] = source

    # Save completed inspection to persistent history.
    try:
        save_inspection_history(
            inspection=result,
            filename=saved_path.name,
            source=source,
        )
    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Inspection completed but history could not be saved: {error}"
        )

    return {
        "success": True,
        "filename": saved_path.name,
        "inspection": result
    }


# Inspection history retrieval endpoint
@router.get("/inspect/history")
async def retrieve_inspection_history(
    request: Request,
    limit: int = 20,
    offset: int = 0,
):
    require_authenticated_user(request)

    if limit < 1 or limit > 100:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 100",
        )

    if offset < 0:
        raise HTTPException(
            status_code=400,
            detail="Offset cannot be negative",
        )

    try:
        history = get_inspection_history(
            limit=limit,
            offset=offset,
        )

        return {
            "success": True,
            **history,
        }

    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve inspection history: {error}",
        )


# Analytics dashboard statistics endpoint
@router.get("/inspect/stats")
async def retrieve_inspection_statistics(request: Request):
    require_authenticated_user(request)

    try:
        statistics = get_inspection_statistics()

        return {
            "success": True,
            "statistics": statistics,
        }

    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve inspection statistics: {error}",
        )


# Secure inspection image retrieval endpoint
@router.get("/inspect/{inspection_id}/image/{image_type}")
async def retrieve_inspection_image(
    request: Request,
    inspection_id: str,
    image_type: Literal["original", "heatmap", "overlay", "mask"],
):
    require_authenticated_user(request)

    # Validate inspection ID format.
    try:
        uuid.UUID(inspection_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid inspection ID",
        )

    # Find the inspection in saved history.
    try:
        offset = 0
        inspection_record = None

        while True:
            history = get_inspection_history(
                limit=100,
                offset=offset,
            )

            for record in history["items"]:
                if record.get("inspection_id") == inspection_id:
                    inspection_record = record
                    break

            if inspection_record is not None:
                break

            offset += len(history["items"])

            if not history["items"] or offset >= history["total"]:
                break

    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve inspection record: {error}",
        )

    if inspection_record is None:
        raise HTTPException(
            status_code=404,
            detail="Inspection not found",
        )

    inspection = inspection_record.get("inspection", {})

    if not isinstance(inspection, dict):
        raise HTTPException(
            status_code=404,
            detail="Inspection image information not found",
        )

    # Get the requested image filename.
    image_filename = inspection.get(image_type)

    if not image_filename:
        raise HTTPException(
            status_code=404,
            detail=f"{image_type} image is not available for this inspection",
        )

    # Only allow the expected inspection-specific filename.
    expected_filename = f"{inspection_id}_{image_type}.png"

    if image_filename != expected_filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid inspection image reference",
        )

    # Resolve and validate the image path.
    resolved_directory = HEATMAP_DIR.resolve()
    image_path = (HEATMAP_DIR / image_filename).resolve()

    if image_path.parent != resolved_directory:
        raise HTTPException(
            status_code=400,
            detail="Invalid image path",
        )

    if not image_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Inspection image file not found",
        )

    return FileResponse(
        path=image_path,
        media_type="image/png",
        filename=image_filename,
    )


# Operator feedback endpoint
@router.post("/inspect/{inspection_id}/feedback")
async def submit_inspection_feedback(
    inspection_id: str,
    payload: FeedbackRequest,
    session_request: Request,
):
    require_authenticated_user(session_request)

    # Verify that the inspection actually exists.
    if not inspection_exists(inspection_id):
        raise HTTPException(
            status_code=404,
            detail="Inspection ID not found in inspection history"
        )

    try:
        record = save_inspection_feedback(
            inspection_id=inspection_id,
            feedback=payload.feedback,
            notes=payload.notes,
        )

        return {
            "success": True,
            "message": "Inspection feedback saved successfully",
            "feedback_record": record,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

# Google Sign-In configuration
GOOGLE_CLIENT_ID = (
    "1071595557519-mpme9kr1s09j3f66sta76tarqt9oob9v"
    ".apps.googleusercontent.com"
)


class GoogleLoginRequest(BaseModel):
    credential: str = Field(min_length=1)



@router.post("/auth/google")
async def google_login(
    payload: GoogleLoginRequest,
    request: Request,
):
    try:
        google_user = id_token.verify_oauth2_token(
            payload.credential,
            google_requests.Request(),
            GOOGLE_CLIENT_ID,
        )

        if google_user.get("email_verified") is not True:
            raise HTTPException(
                status_code=401,
                detail="Google email is not verified",
            )

        user = {
            "google_id": google_user["sub"],
            "email": google_user.get("email"),
            "name": google_user.get("name"),
            "picture": google_user.get("picture"),
        }

        # Create the PROMETHEUS-X application session.
        request.session.clear()
        request.session["user"] = user

        return {
            "success": True,
            "message": "Google login successful",
            "user": user,
        }

    except ValueError:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired Google ID token",
        )

    except (GoogleAuthError, RequestException):
        raise HTTPException(
            status_code=503,
            detail=(
                "Google token verification service is unreachable. "
                "Check the backend network connection and try again."
            ),
        )


@router.get("/auth/me")
async def get_current_user(request: Request):
    user = request.session.get("user")

    if not user:
        raise HTTPException(
            status_code=401,
            detail="Not authenticated",
        )

    return {
        "success": True,
        "authenticated": True,
        "user": user,
    }


@router.post("/auth/logout")
async def logout(request: Request):
    request.session.clear()

    return {
        "success": True,
        "message": "Logged out successfully",
    }
