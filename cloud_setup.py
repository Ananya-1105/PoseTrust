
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

YUNET_RELATIVE_PATH = (
    Path("pretrained")
    / "face_detection"
    / "face_detection_yunet_2023mar.onnx"
)

YUNET_PATH = DEPLOYMENT / YUNET_RELATIVE_PATH

YUNET_SHA256 = (
    "8F2383E4DD3CFBB4553EA8718107FC042"
    "3210DC964F9F4280604804ED2552FA4"
).lower()


# ==================================================
# SHA-256 CALCULATION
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
# VERIFY VISUAL MODEL PACKAGE
# ==================================================

def validate_package(model_root):

    manifest = (
        model_root
        / "deployment_checksums.sha256"
    )

    if not manifest.is_file():

        print(
            "Checksum manifest missing:",
            manifest,
            flush=True,
        )

        return False

    verified = set()
    failed = []

    for line in manifest.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        try:
            expected, relative = line.split("  ", 1)

        except ValueError:
            failed.append(
                f"Invalid manifest entry: {line}"
            )
            continue

        relative = relative.replace("\\", "/")

        path = (model_root / relative).resolve()

        if not path.is_relative_to(
            model_root.resolve()
        ):

            failed.append(f"Unsafe path: {relative}")
            continue

        if path in verified:

            failed.append(
                f"Duplicate entry: {relative}"
            )
            continue

        if not path.is_file():

            failed.append(
                f"Missing artifact: {relative}"
            )
            continue

        if calculate_sha256(path) != (
            expected.strip().lower()
        ):

            failed.append(
                f"Checksum mismatch: {relative}"
            )
            continue

        verified.add(path)

    print(
        "Verified visual artifacts:",
        len(verified),
        flush=True,
    )

    print(
        "Failed visual artifacts:",
        len(failed),
        flush=True,
    )

    for error in failed:
        print(error, flush=True)

    return (
        len(verified) == EXPECTED_ARTIFACTS
        and not failed
    )


# ==================================================
# VERIFY YUNET FACE DETECTOR
# ==================================================

def validate_yunet(deployment_root):

    model_path = (
        deployment_root / YUNET_RELATIVE_PATH
    )

    if not model_path.is_file():

        print(
            "YuNet model missing:",
            model_path,
            flush=True,
        )

        return False

    actual_hash = calculate_sha256(
        model_path
    )

    valid = actual_hash == YUNET_SHA256

    print(
        "YuNet integrity:",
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

            normalized_name = (
                member.filename.replace("\\", "/")
            )

            target = (
                destination / normalized_name
            ).resolve()

            if not target.is_relative_to(
                destination
            ):

                raise RuntimeError(
                    "Unsafe ZIP archive path."
                )

            if (
                member.is_dir()
                or normalized_name.endswith("/")
            ):

                target.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                continue

            if target in extracted_paths:

                raise RuntimeError(
                    "Duplicate ZIP entry: "
                    + normalized_name
                )

            extracted_paths.add(target)

            target.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with archive.open(member) as source:

                with target.open("wb") as output:

                    shutil.copyfileobj(
                        source,
                        output,
                    )

    print(
        "ZIP extraction completed.",
        flush=True,
    )


# ==================================================
# LOCATE COMPLETE DEPLOYMENT DIRECTORY
# ==================================================

def locate_deployment(extraction_root):

    expected = extraction_root / "deployment"

    manifest = (
        expected
        / "visual"
        / "v1.0"
        / "deployment_checksums.sha256"
    )

    if manifest.is_file():

        return expected

    candidates = list(
        extraction_root.rglob(
            "deployment_checksums.sha256"
        )
    )

    if len(candidates) != 1:

        raise RuntimeError(
            "Unable to locate deployment package."
        )

    model_root = candidates[0].parent

    if (
        model_root.name != "v1.0"
        or model_root.parent.name != "visual"
    ):

        raise RuntimeError(
            "Unexpected deployment directory layout."
        )

    return model_root.parent.parent


# ==================================================
# CLOUD MODEL INITIALIZATION
# ==================================================

@st.cache_resource(show_spinner=False)
def prepare_cloud_models():

    with SETUP_LOCK:

        print(
            "POSETRUST CLOUD INITIALIZATION",
            flush=True,
        )

        visual_ready = validate_package(
            MODEL_ROOT
        )

        yunet_ready = validate_yunet(
            DEPLOYMENT
        )

        # Reuse complete verified deployment

        if visual_ready and yunet_ready:

            print(
                "All deployment assets already verified.",
                flush=True,
            )

            return True

        # Protect an existing invalid visual package

        if DEPLOYMENT.exists() and not visual_ready:

            raise RuntimeError(
                "Existing visual deployment is invalid. "
                "Inspect deployment assets before replacement."
            )

        import gdown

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
                "Invalid ZIP SHA-256 configuration."
            )

        with TemporaryDirectory(
            dir=ROOT
        ) as temp:

            temp_path = Path(temp)

            zip_path = temp_path / "models.zip"

            print(
                "Downloading deployment package...",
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
                    "Deployment download failed."
                )

            if calculate_sha256(zip_path) != (
                expected_hash
            ):

                raise RuntimeError(
                    "ZIP SHA-256 verification failed."
                )

            print(
                "ZIP SHA-256 verification: PASSED",
                flush=True,
            )

            extraction_root = (
                temp_path / "extracted"
            )

            extraction_root.mkdir()

            safe_extract(
                zip_path,
                extraction_root,
            )

            staged_deployment = locate_deployment(
                extraction_root
            )

            staged_models = (
                staged_deployment
                / "visual"
                / "v1.0"
            )

            if not validate_package(staged_models):

                raise RuntimeError(
                    "Extracted visual package is invalid."
                )

            if not validate_yunet(staged_deployment):

                raise RuntimeError(
                    "Extracted YuNet model is invalid."
                )

            # Recover missing YuNet model without
            # replacing existing verified visual models

            if visual_ready:

                source = (
                    staged_deployment
                    / YUNET_RELATIVE_PATH
                )

                YUNET_PATH.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                temporary_model = (
                    YUNET_PATH.with_suffix(".tmp")
                )

                shutil.copy2(
                    source,
                    temporary_model,
                )

                temporary_model.replace(
                    YUNET_PATH
                )

                print(
                    "YuNet model recovered successfully.",
                    flush=True,
                )

            else:

                # Fresh installation:
                # Preserve the entire deployment directory

                shutil.move(
                    str(staged_deployment),
                    str(DEPLOYMENT),
                )

                print(
                    "Complete deployment installed.",
                    flush=True,
                )

        # Final integrity verification

        if not validate_package(MODEL_ROOT):

            raise RuntimeError(
                "Final visual verification failed."
            )

        if not validate_yunet(DEPLOYMENT):

            raise RuntimeError(
                "Final YuNet verification failed."
            )

        print("=" * 60, flush=True)

        print(
            "Verified visual artifacts: 53/53",
            flush=True,
        )

        print(
            "YuNet face detector: VERIFIED",
            flush=True,
        )

        print(
            "POSETRUST MODEL DEPLOYMENT: READY",
            flush=True,
        )

        print("=" * 60, flush=True)

        return True
