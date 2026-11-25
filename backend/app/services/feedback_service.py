
import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock


PROJECT_ROOT = Path(__file__).resolve().parents[3]

FEEDBACK_DIR = PROJECT_ROOT / "outputs" / "feedback"

FEEDBACK_FILE = FEEDBACK_DIR / "inspection_feedback.jsonl"

_feedback_lock = Lock()


VALID_FEEDBACK = {
    "confirmed_defect",
    "false_positive",
    "confirmed_normal",
    "missed_defect",
}


def save_inspection_feedback(
    inspection_id: str,
    feedback: str,
    notes: str = "",
):
    if feedback not in VALID_FEEDBACK:
        raise ValueError("Invalid feedback category")

    if not inspection_id.strip():
        raise ValueError("Inspection ID cannot be empty")

    record = {
        "inspection_id": inspection_id,
        "feedback": feedback,
        "notes": notes,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)

    with _feedback_lock:
        with FEEDBACK_FILE.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    return record

