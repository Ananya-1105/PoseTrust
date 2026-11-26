
import hashlib
import json
import uuid

from pathlib import Path
from datetime import datetime, timezone


# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def calculate_sha256(file_bytes):
    """
    Generate the SHA-256 hash of the original file.
    """

    return hashlib.sha256(file_bytes).hexdigest()


def calculate_file_hash(file_path):
    """
    Calculate the SHA-256 hash of a stored file.
    """

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def register_evidence(uploaded_file):
    """
    Save the original uploaded video and
    generate its evidence record.
    """

    file_bytes = uploaded_file.getvalue()

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    # Generate unique investigation ID
    evidence_id = f"PT-{uuid.uuid4().hex[:16].upper()}"

    # Generate SHA-256 hash
    original_hash = calculate_sha256(file_bytes)

    # Create a separate investigation folder
    evidence_folder = UPLOAD_DIR / evidence_id

    evidence_folder.mkdir(
        parents=True,
        exist_ok=False
    )

    # Preserve the original video extension
    extension = Path(uploaded_file.name).suffix.lower()

    allowed_extensions = {
        ".mp4", ".mov", ".avi", ".mkv"
    }

    if extension not in allowed_extensions:
        raise ValueError("Unsupported video format.")

    video_path = evidence_folder / f"original{extension}"

    # Save original video without modifications
    video_path.write_bytes(file_bytes)

    # Verify stored file integrity
    stored_hash = calculate_file_hash(video_path)

    integrity_verified = original_hash == stored_hash

    # Create forensic evidence record
    evidence_record = {

        "evidence_id": evidence_id,

        "original_filename": uploaded_file.name,

        "stored_path": str(video_path),

        "file_size_bytes": len(file_bytes),

        "file_size_mb": round(
            len(file_bytes) / (1024 ** 2), 2
        ),

        "sha256": original_hash,

        "stored_sha256": stored_hash,

        "integrity_verified": integrity_verified,

        "registered_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "status": "Registered"

    }

    # Save evidence record
    record_path = evidence_folder / "evidence.json"

    with open(
        record_path, "w", encoding="utf-8"
    ) as file:

        json.dump(
            evidence_record,
            file,
            indent=4
        )

    return evidence_record
