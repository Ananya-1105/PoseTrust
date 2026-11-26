"""
PoseTrust - Whole-body Pose Estimation

Pretrained RTMW inference using ONNX Runtime.
"""

from functools import lru_cache
from threading import RLock

import time

import cv2
import numpy as np

from rtmlib import Wholebody, draw_skeleton


# -------------------------------------------------
# Configuration
# -------------------------------------------------

POSE_MODE = "lightweight"

POSE_BACKEND = "onnxruntime"

POSE_DEVICE = "cpu"

KEYPOINT_THRESHOLD = 0.4

TOTAL_KEYPOINTS = 133

POSE_LOCK = RLock()


KEYPOINT_GROUPS = {
    "body": (0, 17),
    "feet": (17, 23),
    "face": (23, 91),
    "left_hand": (91, 112),
    "right_hand": (112, 133)
}


# -------------------------------------------------
# Load pretrained model
# -------------------------------------------------

@lru_cache(maxsize=1)
def load_pose_estimator():

    model = Wholebody(
        mode=POSE_MODE,
        to_openpose=False,
        backend=POSE_BACKEND,
        device=POSE_DEVICE
    )

    return model


# -------------------------------------------------
# Whole-body inference
# -------------------------------------------------

def estimate_pose(frame):

    if frame is None or frame.size == 0:
        raise ValueError("Invalid input frame.")

    start = time.perf_counter()

    with POSE_LOCK:

        estimator = load_pose_estimator()

        keypoints, scores = estimator(frame)

    keypoints = np.asarray(keypoints)

    scores = np.asarray(scores)

    if keypoints.size == 0:

        return {
            "person_count": 0,
            "keypoints": np.empty((0, 133, 2)),
            "scores": np.empty((0, 133)),
            "processing_time_seconds":
                time.perf_counter() - start
        }

    if (
        keypoints.ndim != 3
        or keypoints.shape[1:] != (133, 2)
        or scores.shape != keypoints.shape[:2]
    ):

        raise RuntimeError(
            f"Unexpected pose output: "
            f"{keypoints.shape}, {scores.shape}"
        )

    return {
        "person_count": len(keypoints),
        "keypoints": keypoints,
        "scores": scores,
        "processing_time_seconds":
            time.perf_counter() - start
    }


# -------------------------------------------------
# Keypoint visibility analysis
# -------------------------------------------------

def calculate_keypoint_coverage(scores):

    scores = np.asarray(scores)

    coverage = {}

    for group, (start, end) in KEYPOINT_GROUPS.items():

        group_scores = scores[start:end]

        valid_count = int(
            np.sum(
                group_scores >= KEYPOINT_THRESHOLD
            )
        )

        total_count = end - start

        coverage[group] = {
            "total_keypoints": total_count,
            "detected_keypoints": valid_count,
            "coverage": valid_count / total_count
        }

    return coverage


# -------------------------------------------------
# Skeleton visualization
# -------------------------------------------------

def render_skeleton(
    frame,
    pose_result,
    black_background=False
):

    if black_background:

        annotated = np.zeros_like(frame)

    else:

        annotated = frame.copy()

    if pose_result["person_count"] == 0:
        return annotated

    annotated = draw_skeleton(
        annotated,
        pose_result["keypoints"],
        pose_result["scores"],
        openpose_skeleton=False,
        kpt_thr=KEYPOINT_THRESHOLD
    )

    return annotated


# -------------------------------------------------
# Local video smoke test
# -------------------------------------------------

if __name__ == "__main__":

    import sys
    import json

    from pathlib import Path

    if len(sys.argv) < 2:

        print(
            'Usage: python -m modules.pose_estimation '
            '"video_path"'
        )

        sys.exit(1)

    video_path = Path(sys.argv[1])

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        capture.release()
        raise RuntimeError("Unable to open video.")

    success, frame = capture.read()

    capture.release()

    if not success:
        raise RuntimeError("Unable to read frame.")

    result = estimate_pose(frame)

    print("=" * 60)

    print("POSETRUST - WHOLEBODY POSE ESTIMATION")

    print("=" * 60)

    print("Device:", POSE_DEVICE)

    print("Persons Detected:", result["person_count"])

    print("Keypoint Shape:", result["keypoints"].shape)

    print("Score Shape:", result["scores"].shape)

    print(
        "Processing Time:",
        round(result["processing_time_seconds"], 3),
        "seconds"
    )

    if result["person_count"] > 0:

        coverage = calculate_keypoint_coverage(
            result["scores"][0]
        )

        print("\nKeypoint Coverage:")

        print(json.dumps(coverage, indent=4))

    output_folder = (
        Path(__file__).resolve().parents[1]
        / "outputs"
        / "pose_smoke_test"
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    skeleton = render_skeleton(
        frame,
        result
    )

    skeleton_only = render_skeleton(
        frame,
        result,
        black_background=True
    )

    cv2.imwrite(
        str(output_folder / "original.jpg"),
        frame
    )

    cv2.imwrite(
        str(output_folder / "skeleton_overlay.jpg"),
        skeleton
    )

    cv2.imwrite(
        str(output_folder / "skeleton_only.jpg"),
        skeleton_only
    )

    print("\nOutput Folder:", output_folder)

    print("Pose Estimation Execution: PASSED")