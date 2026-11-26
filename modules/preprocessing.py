
import cv2
import math

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_video_metadata(video_path):
    """
    Extract technical metadata from a video.
    """

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise ValueError("Unable to open the video file.")

    try:

        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_count = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        valid_fps = math.isfinite(fps) and fps > 0

        duration = (
            frame_count / fps
            if valid_fps and frame_count > 0
            else None
        )

        metadata = {

            "fps": round(fps, 2) if valid_fps else None,

            "total_frames": frame_count,

            "width": width,

            "height": height,

            "resolution": f"{width} x {height}",

            "duration_seconds": (
                round(duration, 2)
                if duration is not None
                else None
            )

        }

        return metadata

    finally:

        cap.release()


def extract_sample_frames(
    video_path,
    evidence_id,
    number_of_frames=10
):
    """
    Extract evenly distributed sample frames.
    """

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise ValueError("Unable to read video.")

    try:

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = cap.get(cv2.CAP_PROP_FPS)

        if total_frames <= 0:
            raise ValueError(
                "Video contains no readable frames."
            )

        valid_fps = math.isfinite(fps) and fps > 0

        frame_folder = (
            OUTPUT_DIR / evidence_id / "frames"
        )

        frame_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        sample_count = min(
            number_of_frames,
            total_frames
        )

        if sample_count <= 0:
            raise ValueError(
                "Sample count must be positive."
            )

        if sample_count == 1:

            frame_indices = [0]

        else:

            frame_indices = [
                round(
                    i * (total_frames - 1)
                    / (sample_count - 1)
                )
                for i in range(sample_count)
            ]

        extracted_frames = []

        for frame_number in frame_indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number
            )

            success, frame = cap.read()

            if not success:
                continue

            timestamp = (
                frame_number / fps
                if valid_fps
                else None
            )

            frame_path = frame_folder / (
                f"frame_{frame_number:06d}.jpg"
            )

            saved = cv2.imwrite(
                str(frame_path), frame
            )

            if not saved:
                continue

            extracted_frames.append({

                "frame_number": frame_number,

                "timestamp_seconds": (
                    round(timestamp, 3)
                    if timestamp is not None
                    else None
                ),

                "frame_path": str(frame_path)

            })

        if not extracted_frames:
            raise ValueError(
                "No sample frames could be extracted."
            )

        return extracted_frames

    finally:

        cap.release()
