"""
PoseTrust - Centralized Visual Model Registry

Responsible for deployment artifact management,
configuration recovery and integrity verification.
"""

from pathlib import Path
from functools import lru_cache

import hashlib
import json
import torch


# -------------------------------------------------
# Project configuration
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEPLOYMENT_ROOT = (
    PROJECT_ROOT
    / "deployment"
    / "visual"
    / "v1.0"
)

CONFIG_ROOT = DEPLOYMENT_ROOT / "Configs"

MODEL_ROOT = DEPLOYMENT_ROOT / "Models"

DEVICE = torch.device("cpu")

CLASS_MAPPING = {
    "fake": 0,
    "real": 1
}

CLASS_NAMES = {
    0: "Fake",
    1: "Real"
}


# -------------------------------------------------
# Model artifact paths
# -------------------------------------------------

MODEL_PATHS = {

    "efficientnet_b0": (
        MODEL_ROOT
        / "EfficientNet_B0"
        / "efficientnet_b0_best.pth"
    ),

    "vit_backbone": (
        MODEL_ROOT
        / "ViT_B16"
        / "vit_b16_frozen_backbone.pth"
    ),

    "vit_classifier": (
        MODEL_ROOT
        / "ViT_B16"
        / "vit_classifier_head.npz"
    ),

    "fft_classifier": (
        MODEL_ROOT
        / "FFT"
        / "fft_only_classifier.npz"
    ),

    "fusion_classifier": (
        MODEL_ROOT
        / "ViT_FFT_Fusion"
        / "vit_fft_fusion_classifier.npz"
    )

}


# -------------------------------------------------
# Configuration paths
# -------------------------------------------------

CONFIG_PATHS = {

    "deployment": (
        DEPLOYMENT_ROOT
        / "visual_deployment_config.json"
    ),

    "dataset": (
        CONFIG_ROOT
        / "visual_dataset_config.json"
    ),

    "efficientnet": (
        MODEL_ROOT
        / "EfficientNet_B0"
        / "model_config.json"
    ),

    "vit": (
        CONFIG_ROOT
        / "vit_b16_feature_config.json"
    ),

    "fft": (
        CONFIG_ROOT
        / "fft_feature_config.json"
    ),

    "fusion": (
        CONFIG_ROOT
        / "vit_fft_fusion_config.json"
    ),

    "experiment_lock": (
        CONFIG_ROOT
        / "visual_comparative_experiment_lock.json"
    )

}


# -------------------------------------------------
# SHA-256 calculation
# -------------------------------------------------

def calculate_sha256(file_path):

    file_path = Path(file_path)

    digest = hashlib.sha256()

    with file_path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


# -------------------------------------------------
# Configuration recovery
# -------------------------------------------------

@lru_cache(maxsize=None)
def load_config(config_name):

    if config_name not in CONFIG_PATHS:

        raise KeyError(
            f"Unknown configuration: {config_name}"
        )

    config_path = CONFIG_PATHS[config_name]

    if not config_path.is_file():

        raise FileNotFoundError(config_path)

    with config_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# -------------------------------------------------
# Model path recovery
# -------------------------------------------------

def get_model_path(model_name):

    if model_name not in MODEL_PATHS:

        raise KeyError(
            f"Unknown model: {model_name}"
        )

    model_path = MODEL_PATHS[model_name]

    if not model_path.is_file():

        raise FileNotFoundError(model_path)

    return model_path


# -------------------------------------------------
# Full deployment integrity verification
# -------------------------------------------------

def verify_deployment():

    checksum_file = (
        DEPLOYMENT_ROOT
        / "deployment_checksums.sha256"
    )

    if not checksum_file.is_file():

        raise FileNotFoundError(
            f"Checksum manifest not found: {checksum_file}"
        )

    verified = []

    failed = []

    for line in checksum_file.read_text(
        encoding="utf-8"
    ).splitlines():

        if not line.strip():

            continue

        expected_hash, relative_path = line.split(
            "  ",
            1
        )

        artifact_path = (
            DEPLOYMENT_ROOT / relative_path
        ).resolve()

        if not artifact_path.is_relative_to(
            DEPLOYMENT_ROOT.resolve()
        ):

            failed.append(relative_path)

            continue

        if not artifact_path.is_file():

            failed.append(relative_path)

            continue

        actual_hash = calculate_sha256(
            artifact_path
        )

        if actual_hash == expected_hash:

            verified.append(relative_path)

        else:

            failed.append(relative_path)

    return {

        "verified_artifacts": len(verified),

        "failed_artifacts": len(failed),

        "verified_files": verified,

        "failed_files": failed,

        "status": (

            "PASSED"
            if not failed and len(verified) == 53
            else "FAILED"

        )

    }


# -------------------------------------------------
# Required model availability
# -------------------------------------------------

def verify_model_availability():

    return {

        name: path.is_file()

        for name, path in MODEL_PATHS.items()

    }


# -------------------------------------------------
# Registry diagnostics
# -------------------------------------------------

def run_diagnostics():

    print("=" * 65)

    print("POSETRUST - LOCAL MODEL REGISTRY")

    print("=" * 65)

    print("Project Root:", PROJECT_ROOT)

    print("Deployment Root:", DEPLOYMENT_ROOT)

    print("Execution Device:", DEVICE)

    print("PyTorch Version:", torch.__version__)

    print("\nModel Availability:")

    availability = verify_model_availability()

    for name, available in availability.items():

        status = (
            "AVAILABLE"
            if available
            else "MISSING"
        )

        print(f"{name:<25}: {status}")

    if not all(availability.values()):

        raise RuntimeError(
            "Required model artifacts are missing."
        )

    print("\nVerifying deployment checksums...")

    verification = verify_deployment()

    print(

        "Verified Artifacts:",

        verification["verified_artifacts"]

    )

    print(

        "Failed Artifacts:",

        verification["failed_artifacts"]

    )

    print(

        "Deployment Integrity:",

        verification["status"]

    )

    if verification["status"] != "PASSED":

        print(
            verification["failed_files"]
        )

        raise RuntimeError(
            "Deployment integrity verification failed."
        )

    deployment_config = load_config(
        "deployment"
    )

    print(

        "Deployment Version:",

        deployment_config["deployment_version"]

    )

    print(

        "Primary Detector:",

        deployment_config[
            "recommended_current_primary_detector"
        ]

    )

    print("\nLocal Model Registry: READY")


if __name__ == "__main__":

    run_diagnostics()