"""
PoseTrust - Video Visual Evidence Analysis
"""

import time

from pathlib import Path

import cv2
import numpy as np

from modules.face_detection import (
    create_face_detector,
    analyze_face,
    draw_face_box
)

from modules.visual_inference import analyze_image


MODEL_NAMES = {

    "efficientnet": "EfficientNet-B0",

    "vit": "Frozen ViT-B/16",

    "fft": "FFT-only",

    "fusion": "ViT + FFT"

}


def analyze_video(

    video_path,

    sample_count=10,

    include_research_models=False,

    progress_callback=None

):

    video_path = Path(video_path)

    if not video_path.is_file():

        raise FileNotFoundError(video_path)

    start = time.perf_counter()

    detector = create_face_detector()

    capture = cv2.VideoCapture(
        str(video_path)
    )

    if not capture.isOpened():

        capture.release()

        raise RuntimeError(
            "Unable to open video."
        )

    total_frames = int(

        capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        )

    )

    fps = float(

        capture.get(
            cv2.CAP_PROP_FPS
        )

    )

    if total_frames <= 0 or fps <= 0:

        capture.release()

        raise RuntimeError(
            "Invalid video metadata."
        )

    indices = np.unique(

        np.linspace(

            0,

            total_frames - 1,

            min(sample_count, total_frames),

            dtype=int

        )

    )

    frame_results = []

    previews = []

    valid_faces = 0

    skipped_frames = 0

    low_quality_frames = 0

    multiple_face_frames = 0

    try:

        for position, frame_index in enumerate(
            indices
        ):

            capture.set(

                cv2.CAP_PROP_POS_FRAMES,

                int(frame_index)

            )

            success, frame = capture.read()

            record = {

                "frame_index": int(frame_index),

                "timestamp_seconds": round(

                    frame_index / fps,

                    3

                ),

                "status": "pending"

            }

            if not success:

                record["status"] = "decode_failed"

                skipped_frames += 1

            else:

                face_result = analyze_face(

                    frame,

                    detector

                )

                if face_result is None:

                    record["status"] = "no_valid_face"

                    skipped_frames += 1

                else:

                    valid_faces += 1

                    if face_result["quality_warning"]:

                        low_quality_frames += 1

                    if face_result["face_count"] > 1:

                        multiple_face_frames += 1

                    analysis = analyze_image(

                        face_result["image"],

                        include_research_models=

                            include_research_models

                    )

                    record.update({

                        "status": "analyzed",

                        "face_count":

                            face_result["face_count"],

                        "face_detection_score":

                            face_result["detection_score"],

                        "blur_score":

                            face_result["blur_score"],

                        "quality_warning":

                            face_result["quality_warning"],

                        "predictions":

                            analysis["predictions"]

                    })

                    annotated = draw_face_box(

                        frame,

                        face_result

                    )

                    previews.append({

                        "frame_index":

                            int(frame_index),

                        "timestamp_seconds":

                            record["timestamp_seconds"],

                        "image":

                            cv2.cvtColor(

                                annotated,

                                cv2.COLOR_BGR2RGB

                            ),

                        "face":

                            np.asarray(
                                face_result["image"]
                            ),

                        "prediction":

                            analysis["predictions"][
                                "efficientnet"
                            ]["prediction"]

                    })

            frame_results.append(record)

            if progress_callback:

                progress_callback(

                    (position + 1) / len(indices)

                )

    finally:

        capture.release()


    # Aggregate image-level model scores

    model_summary = {}

    for model_key, model_name in MODEL_NAMES.items():

        scores = [

            record["predictions"][
                model_key
            ]["fake_score"]

            for record in frame_results

            if record["status"] == "analyzed"

            and model_key in record["predictions"]

        ]

        if not scores:

            continue

        model_summary[model_key] = {

            "model": model_name,

            "analyzed_frames": len(scores),

            "mean_fake_score":

                float(np.mean(scores)),

            "median_fake_score":

                float(np.median(scores)),

            "maximum_fake_score":

                float(np.max(scores)),

            "fake_predicted_frames":

                int(
                    np.sum(
                        np.asarray(scores) >= 0.5
                    )
                )

        }


    face_coverage = (

        valid_faces / len(indices)

        if len(indices)

        else 0.0

    )


    # Preliminary evidence assessment

    if valid_faces < 3 or face_coverage < 0.5:

        assessment = "Insufficient visual evidence"

    else:

        score = model_summary[
            "efficientnet"
        ]["mean_fake_score"]

        if score >= 0.5:

            assessment = (
                "Potential manipulation indicators"
            )

        else:

            assessment = (
                "Lower observed manipulation score"
            )


    return {

        "video_name": video_path.name,

        "total_video_frames": total_frames,

        "fps": fps,

        "duration_seconds": total_frames / fps,

        "sampled_frames": len(indices),

        "valid_face_frames": valid_faces,

        "skipped_frames": skipped_frames,

        "low_quality_frames": low_quality_frames,

        "multiple_face_frames": multiple_face_frames,

        "face_coverage": face_coverage,

        "assessment": assessment,

        "model_summary": model_summary,

        "frame_results": frame_results,

        "previews": previews,

        "processing_time_seconds": round(

            time.perf_counter() - start,

            3

        ),

        "evaluation_scope":

            "Preliminary sampled-frame visual analysis"

    }


if __name__ == "__main__":

    import sys
    import json

    if len(sys.argv) < 2:

        print(

            'Usage: python -m modules.video_analysis '
            '"video_path"'

        )

        sys.exit(1)

    result = analyze_video(

        sys.argv[1],

        sample_count=10,

        include_research_models=True

    )

    result.pop("previews")

    result.pop("frame_results")

    print(

        json.dumps(

            result,

            indent=4

        )

    )