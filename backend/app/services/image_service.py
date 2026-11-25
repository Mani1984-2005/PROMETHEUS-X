from PIL import Image, ImageOps
from uuid import uuid4

def inspect_image(image: Image.Image, source: str):
    """
    Shared inspection entry point.
    Laptop and Android uploads will use this same function.
    AI model integration comes next.
    """

    return {
        "inspection_id": str(uuid4()),
        "source": source,
        "image_width": image.width,
        "image_height": image.height,
        "inspection_status": "awaiting_model",
        "model_status": "not_loaded",
        "anomaly_score": None,
        "severity": None,
        "localization": None,
        "message": "Image received successfully. AI inspection is not yet activated."
    }
