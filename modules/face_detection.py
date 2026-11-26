"""
PoseTrust - Facial Evidence Localization
"""

from pathlib import Path

import cv2
import numpy as np

from PIL import Image

from modules.model_registry import PROJECT_ROOT


FACE_MODEL_PATH = (
    PROJECT_ROOT
    / "deployment"
    / "pretrained"
    / "face_detection"
    / "face_detection_yunet_2023mar.onnx"
)

DETECTION_THRESHOLD = 0.7

BLUR_THRESHOLD = 23.096480771899223

MIN_FACE_SIZE = 40


def create_face_detector():

    if not FACE_MODEL_PATH.is_file():

        raise FileNotFoundError(
            FACE_MODEL_PATH
        )

    return cv2.FaceDetectorYN.create(

        str(FACE_MODEL_PATH),

        "",

        (320, 320),

        DETECTION_THRESHOLD,

        0.3,

        5000

    )


def detect_faces(frame, detector):

    height, width = frame.shape[:2]

    detector.setInputSize(
        (width, height)
    )

    _, faces = detector.detect(frame)

    if faces is None:

        return []

    return sorted(

        faces,

        key=lambda face: face[2] * face[3],

        reverse=True

    )


def extract_face(frame, face):

    height, width = frame.shape[:2]

    x, y, w, h = face[:4]

    if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:

        return None

    # Add a small crop margin

    margin = 0.15

    x1 = max(
        0, int(x - w * margin)
    )

    y1 = max(
        0, int(y - h * margin)
    )

    x2 = min(
        width, int(x + w * (1 + margin))
    )

    y2 = min(
        height, int(y + h * (1 + margin))
    )

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:

        return None

    rgb = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(rgb).resize(

        (128, 128),

        Image.Resampling.BILINEAR

    )

    gray = cv2.cvtColor(

        np.asarray(image),

        cv2.COLOR_RGB2GRAY

    )

    blur_score = float(

        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()

    )

    return {

        "image": image,

        "bbox": [x1, y1, x2, y2],

        "detection_score": float(face[-1]),

        "blur_score": blur_score,

        "quality_warning": (
            blur_score <= BLUR_THRESHOLD
        )

    }


def analyze_face(frame, detector):

    faces = detect_faces(
        frame,
        detector
    )

    if not faces:

        return None

    result = extract_face(
        frame,
        faces[0]
    )

    if result is not None:

        result["face_count"] = len(faces)

    return result


def draw_face_box(frame, face_result):

    annotated = frame.copy()

    x1, y1, x2, y2 = face_result["bbox"]

    color = (107, 78, 73)

    cv2.rectangle(

        annotated,

        (x1, y1),

        (x2, y2),

        color,

        2

    )

    label = (

        f"Face: "

        f"{face_result['detection_score']:.2f}"

    )

    cv2.putText(

        annotated,

        label,

        (x1, max(20, y1 - 10)),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.6,

        color,

        2

    )

    return annotated


if __name__ == "__main__":

    detector = create_face_detector()

    print("YuNet Model: LOADED")

    print("Detection Threshold:", DETECTION_THRESHOLD)

    print("Native Face Resolution: 128 x 128")

    print("Face Detection Module: READY")