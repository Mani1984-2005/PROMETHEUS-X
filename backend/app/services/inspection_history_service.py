
import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock


PROJECT_ROOT = Path(__file__).resolve().parents[3]

HISTORY_DIR = PROJECT_ROOT / "outputs" / "inspection_history"
HISTORY_FILE = HISTORY_DIR / "inspection_history.jsonl"

_history_lock = Lock()


def save_inspection_history(
    inspection: dict,
    filename: str,
    source: str,
):
    inspection_id = inspection.get("inspection_id")

    if not inspection_id:
        raise ValueError("Inspection ID is missing")

    record = {
        "inspection_id": inspection_id,
        "filename": filename,
        "source": source,
        "inspection": inspection,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    with _history_lock:
        with HISTORY_FILE.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    return record


def inspection_exists(inspection_id: str) -> bool:
    if not inspection_id or not inspection_id.strip():
        return False

    if not HISTORY_FILE.exists():
        return False

    with _history_lock:
        with HISTORY_FILE.open("r", encoding="utf-8-sig") as file:
            for line in file:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if record.get("inspection_id") == inspection_id:
                    return True

    return False


def get_inspection_history(
    limit: int = 20,
    offset: int = 0,
) -> dict:
    """Retrieve inspection history, newest first, with pagination."""

    if limit < 1 or limit > 100:
        raise ValueError("Limit must be between 1 and 100")

    if offset < 0:
        raise ValueError("Offset cannot be negative")

    if not HISTORY_FILE.exists():
        return {
            "total": 0,
            "limit": limit,
            "offset": offset,
            "items": [],
        }

    records = []

    with _history_lock:
        with HISTORY_FILE.open("r", encoding="utf-8-sig") as file:
            for line in file:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if isinstance(record, dict):
                    records.append(record)

    # Newest inspection first.
    records.reverse()

    return {
        "total": len(records),
        "limit": limit,
        "offset": offset,
        "items": records[offset:offset + limit],
    }

def get_inspection_statistics() -> dict:
    """Calculate dashboard statistics from saved inspection history."""

    statistics = {
        "total_inspections": 0,
        "anomalies_detected": 0,
        "normal_inspections": 0,
        "severity_breakdown": {
            "low": 0,
            "medium": 0,
            "high": 0,
            "unknown": 0,
        },
        "source_breakdown": {
            "laptop": 0,
            "phone": 0,
            "other": 0,
        },
        "distribution_shifts_detected": 0,
    }

    if not HISTORY_FILE.exists():
        return statistics

    with _history_lock:
        with HISTORY_FILE.open("r", encoding="utf-8-sig") as file:
            for line in file:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if not isinstance(record, dict):
                    continue

                inspection = record.get("inspection", {})

                if not isinstance(inspection, dict):
                    continue

                statistics["total_inspections"] += 1

                # Anomaly statistics
                if inspection.get("is_anomaly") is True:
                    statistics["anomalies_detected"] += 1
                elif inspection.get("is_anomaly") is False:
                    statistics["normal_inspections"] += 1

                # Severity statistics
                severity = inspection.get("severity", {})
                severity_level = (
                    severity.get("severity_level", "unknown")
                    if isinstance(severity, dict)
                    else "unknown"
                )

                if severity_level not in ("low", "medium", "high"):
                    severity_level = "unknown"

                statistics["severity_breakdown"][severity_level] += 1

                # Input source statistics
                source = record.get("source", "other")

                if source not in ("laptop", "phone"):
                    source = "other"

                statistics["source_breakdown"][source] += 1

                # Distribution shift statistics
                shift = inspection.get("distribution_shift", {})

                if (
                    isinstance(shift, dict)
                    and shift.get("is_shift_detected") is True
                ):
                    statistics["distribution_shifts_detected"] += 1

    return statistics
