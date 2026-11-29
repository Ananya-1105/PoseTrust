
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from threading import RLock
import hashlib
import shutil

import streamlit as st

ROOT = Path(__file__).resolve().parent

DEPLOYMENT = ROOT / "deployment"

MODEL_ROOT = DEPLOYMENT / "visual" / "v1.0"

SETUP_LOCK = RLock()


def calculate_sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def validate_package(model_root):

    manifest = model_root / "deployment_checksums.sha256"

    if not manifest.is_file():
        return False

    count = 0

    for line in manifest.read_text(
        encoding="utf-8"
    ).splitlines():

        if not line.strip():
            continue

        expected, relative = line.split("  ", 1)

        path = (model_root / relative).resolve()

        if not path.is_relative_to(model_root.resolve()):
            return False

        if not path.is_file():
            return False

        if calculate_sha256(path) != expected.lower():
            return False

        count += 1

    return count == 53


def safe_extract(zip_path, destination):

    destination = destination.resolve()

    with ZipFile(zip_path, "r") as archive:

        for member in archive.infolist():

            target = (
                destination / member.filename
            ).resolve()

            if not target.is_relative_to(destination):
                raise RuntimeError(
                    "Unsafe ZIP archive path detected."
                )

        archive.extractall(destination)


@st.cache_resource(show_spinner=False)
def prepare_cloud_models():

    with SETUP_LOCK:

        if validate_package(MODEL_ROOT):
            return True

        if DEPLOYMENT.exists():
            raise RuntimeError(
                "Existing deployment is incomplete or invalid. "
                "Inspect the deployment folder before replacing it."
            )

        import gdown

        drive_id = st.secrets["MODEL_DRIVE_ID"]

        expected_hash = st.secrets[
            "MODEL_ZIP_SHA256"
        ].strip().lower()

        with TemporaryDirectory(dir=ROOT) as temp:

            temp_path = Path(temp)

            zip_path = temp_path / "models.zip"

            downloaded = gdown.download(
                id=drive_id,
                output=str(zip_path),
                quiet=False,
            )

            if not downloaded or not zip_path.is_file():
                raise RuntimeError(
                    "Model package download failed."
                )

            actual_hash = calculate_sha256(zip_path)

            if actual_hash != expected_hash:
                raise RuntimeError(
                    "Model ZIP checksum verification failed."
                )

            extraction_root = temp_path / "extracted"

            extraction_root.mkdir()

            safe_extract(zip_path, extraction_root)

            source = extraction_root / "deployment"

            staged_models = source / "visual" / "v1.0"

            if not validate_package(staged_models):
                raise RuntimeError(
                    "Extracted model package integrity check failed."
                )

            shutil.move(
                str(source),
                str(DEPLOYMENT),
            )

        return True
