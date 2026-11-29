
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from threading import RLock

import hashlib
import shutil
import streamlit as st


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DEPLOYMENT = ROOT / "deployment"

MODEL_ROOT = DEPLOYMENT / "visual" / "v1.0"

EXPECTED_ARTIFACTS = 53

SETUP_LOCK = RLock()


# ==================================================
# SHA-256 CHECKSUM
# ==================================================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


# ==================================================
# DEPLOYMENT PACKAGE VERIFICATION
# ==================================================

def validate_package(model_root):

    manifest = (
        model_root
        / "deployment_checksums.sha256"
    )

    print(
        "Checking model directory:",
        model_root,
        flush=True,
    )

    if not manifest.is_file():

        print(
            "Checksum manifest missing:",
            manifest,
            flush=True,
        )

        return False

    count = 0

    failed = []

    verified_paths = set()

    for line in manifest.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        try:

            expected, relative = line.split(
                "  ", 1
            )

        except ValueError:

            failed.append(
                f"Invalid manifest entry: {line}"
            )

            continue

        # Normalize Windows path separators

        relative = relative.replace("\\", "/")

        path = (
            model_root / relative
        ).resolve()

        # Prevent access outside model directory

        if not path.is_relative_to(
            model_root.resolve()
        ):

            failed.append(
                f"Unsafe path: {relative}"
            )

            continue

        if path in verified_paths:

            failed.append(
                f"Duplicate manifest entry: {relative}"
            )

            continue

        if not path.is_file():

            failed.append(
                f"Missing file: {relative}"
            )

            continue

        actual_hash = calculate_sha256(path)

        if actual_hash != expected.strip().lower():

            failed.append(
                f"Checksum mismatch: {relative}"
            )

            continue

        verified_paths.add(path)

        count += 1

    print(
        "Verified artifacts:",
        count,
        flush=True,
    )

    print(
        "Failed artifacts:",
        len(failed),
        flush=True,
    )

    for error in failed:

        print(error, flush=True)

    valid = (
        count == EXPECTED_ARTIFACTS
        and not failed
    )

    print(
        "Deployment integrity:",
        "PASSED" if valid else "FAILED",
        flush=True,
    )

    return valid


# ==================================================
# SAFE CROSS-PLATFORM ZIP EXTRACTION
# ==================================================

def safe_extract(zip_path, destination):

    destination = destination.resolve()

    extracted_paths = set()

    with ZipFile(zip_path, "r") as archive:

        print(
            "ZIP archive entries:",
            len(archive.infolist()),
            flush=True,
        )

        for member in archive.infolist():

            # Windows to Linux path compatibility

            normalized_name = (
                member.filename.replace("\\", "/")
            )

            target = (
                destination / normalized_name
            ).resolve()

            # Prevent unsafe extraction paths

            if not target.is_relative_to(
                destination
            ):

                raise RuntimeError(
                    "Unsafe ZIP archive path detected."
                )

            # Create directories

            if (
                member.is_dir()
                or normalized_name.endswith("/")
            ):

                target.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                continue

            # Prevent duplicate file extraction

            if target in extracted_paths:

                raise RuntimeError(
                    "Duplicate ZIP entry detected: "
                    + normalized_name
                )

            extracted_paths.add(target)

            # Create parent directory

            target.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            # Extract file using normalized path

            with archive.open(member) as source:

                with target.open("wb") as output:

                    shutil.copyfileobj(
                        source,
                        output,
                    )

    print(
        "ZIP extraction completed successfully.",
        flush=True,
    )


# ==================================================
# LOCATE EXTRACTED DEPLOYMENT PACKAGE
# ==================================================

def locate_model_package(extraction_root):

    # Expected ZIP structure:
    # deployment/visual/v1.0/

    expected = (
        extraction_root
        / "deployment"
        / "visual"
        / "v1.0"
    )

    manifest_name = (
        "deployment_checksums.sha256"
    )

    if (expected / manifest_name).is_file():

        print(
            "Expected deployment structure found.",
            flush=True,
        )

        return expected

    # Recover package if ZIP has a different
    # enclosing directory structure

    candidates = list(
        extraction_root.rglob(manifest_name)
    )

    print(
        "Located checksum manifests:",
        len(candidates),
        flush=True,
    )

    if len(candidates) != 1:

        print(
            "Extracted top-level entries:",
            [
                path.name
                for path in extraction_root.iterdir()
            ],
            flush=True,
        )

        raise RuntimeError(
            "Unable to uniquely locate "
            "the extracted model package."
        )

    model_root = candidates[0].parent

    print(
        "Recovered model package:",
        model_root,
        flush=True,
    )

    return model_root


# ==================================================
# CLOUD MODEL INITIALIZATION
# ==================================================

@st.cache_resource(show_spinner=False)
def prepare_cloud_models():

    with SETUP_LOCK:

        print(
            "=" * 60,
            flush=True,
        )

        print(
            "POSETRUST CLOUD INITIALIZATION",
            flush=True,
        )

        print(
            "=" * 60,
            flush=True,
        )

        # Existing local or cloud deployment

        if validate_package(MODEL_ROOT):

            print(
                "Existing model package verified.",
                flush=True,
            )

            return True

        # Do not overwrite an existing invalid package

        if DEPLOYMENT.exists():

            raise RuntimeError(
                "Existing deployment directory is "
                "incomplete or invalid. "
                "Inspect deployment assets before "
                "replacing them."
            )

        import gdown

        # Read Streamlit secrets

        drive_id = st.secrets[
            "MODEL_DRIVE_ID"
        ].strip()

        expected_hash = st.secrets[
            "MODEL_ZIP_SHA256"
        ].strip().lower()

        if (
            len(expected_hash) != 64
            or any(
                char not in "0123456789abcdef"
                for char in expected_hash
            )
        ):

            raise RuntimeError(
                "Invalid SHA-256 value in secrets."
            )

        # Temporary download and extraction workspace

        with TemporaryDirectory(
            dir=ROOT
        ) as temp:

            temp_path = Path(temp)

            zip_path = temp_path / "models.zip"

            print(
                "Downloading model package...",
                flush=True,
            )

            downloaded = gdown.download(
                id=drive_id,
                output=str(zip_path),
                quiet=False,
            )

            if (
                not downloaded
                or not zip_path.is_file()
            ):

                raise RuntimeError(
                    "Model package download failed."
                )

            print(
                "Downloaded bytes:",
                zip_path.stat().st_size,
                flush=True,
            )

            # Verify downloaded ZIP

            print(
                "Verifying ZIP SHA-256...",
                flush=True,
            )

            actual_hash = calculate_sha256(
                zip_path
            )

            if actual_hash != expected_hash:

                raise RuntimeError(
                    "Model ZIP checksum "
                    "verification failed."
                )

            print(
                "ZIP SHA-256 verification: PASSED",
                flush=True,
            )

            # Extract ZIP

            extraction_root = (
                temp_path / "extracted"
            )

            extraction_root.mkdir()

            safe_extract(
                zip_path,
                extraction_root,
            )

            # Locate extracted model package

            staged_models = locate_model_package(
                extraction_root
            )

            # Validate all model artifacts

            if not validate_package(staged_models):

                raise RuntimeError(
                    "Extracted model package "
                    "integrity check failed. "
                    "Inspect deployment logs."
                )

            # Build final deployment structure
            # inside the temporary directory first

            staged_deployment = (
                temp_path / "ready_deployment"
            )

            staged_target = (
                staged_deployment
                / "visual"
                / "v1.0"
            )

            staged_target.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.move(
                str(staged_models),
                str(staged_target),
            )

            # Publish verified deployment

            shutil.move(
                str(staged_deployment),
                str(DEPLOYMENT),
            )

        # Final deployment verification

        if not validate_package(MODEL_ROOT):

            raise RuntimeError(
                "Final deployment verification failed."
            )

        print(
            "=" * 60,
            flush=True,
        )

        print(
            "POSETRUST MODEL DEPLOYMENT: READY",
            flush=True,
        )

        print(
            "=" * 60,
            flush=True,
        )

        return True
