
import json
import math

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from modules.investigation_manager import (
    get_evidence,
    verify_evidence,
)

from modules.pose_estimation import (
    estimate_pose,
    render_skeleton,
    calculate_keypoint_coverage,
    KEYPOINT_THRESHOLD,
    TOTAL_KEYPOINTS,
)


def read_video_frame(video_path, frame_index):
    capture = cv2.VideoCapture(str(video_path))

    try:
        if not capture.isOpened():
            raise ValueError("Unable to open registered video.")

        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = capture.read()

        if not success:
            raise ValueError("Unable to extract selected frame.")

        return frame

    finally:
        capture.release()


def render_pose_dynamics():

    st.caption("WORKSPACE / GEOMETRIC INTELLIGENCE")
    st.title("Whole-body pose investigation")

    st.caption(
        "Inspect anatomical landmarks and geometric "
        "representations from registered video evidence."
    )

    st.info(
        "Preliminary landmark extraction only. "
        "Temporal pose-based deepfake classification "
        "has not yet been implemented or validated."
    )

    case_id = st.session_state.get("active_evidence_id")

    if not case_id:
        st.info(
            "Register evidence or select an investigation "
            "from the sidebar."
        )
        return

    try:
        evidence = get_evidence(case_id)
        verify_evidence(evidence)

    except Exception as exc:
        st.error(str(exc))
        return

    video_path = evidence["stored_path"]
    digest = evidence["sha256"]

    st.caption(
        f"Active investigation: {case_id} | "
        f"{evidence['original_filename']}"
    )

    capture = cv2.VideoCapture(video_path)

    try:
        if not capture.isOpened():
            st.error("Unable to open video.")
            return

        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = capture.get(cv2.CAP_PROP_FPS)

    finally:
        capture.release()

    if frame_count <= 0:
        st.error("No readable video frames.")
        return

    # Investigation configuration

    with st.container(border=True):

        left, right = st.columns([3, 2])

        with left:
            st.video(video_path)
            st.caption("Registered video evidence")

        with right:

            st.subheader("Analysis settings")

            st.write("Model: RTMW / RTMLib")
            st.write("Execution device: CPU")
            st.write("Landmarks per person: 133")

            if frame_count > 1:
                frame_index = st.slider(
                    "Select video frame",
                    min_value=0,
                    max_value=frame_count - 1,
                    value=0,
                    key=f"pose_frame_{case_id}",
                )
            else:
                frame_index = 0
                st.caption("Single-frame video")

            timestamp = (
                frame_index / fps
                if math.isfinite(fps) and fps > 0
                else None
            )

            if timestamp is not None:
                st.caption(
                    f"Timestamp: {timestamp:.2f} seconds"
                )

            run = st.button(
                "Run whole-body analysis",
                icon=":material/accessibility_new:",
                type="primary",
                width="stretch",
            )

    # Keep results associated with the correct evidence
    # and the selected frame.

    result_key = (
        f"pose_result_{case_id}_{digest}_{frame_index}"
    )

    if run:

        try:

            with st.spinner(
                "Extracting whole-body landmarks..."
            ):

                verify_evidence(evidence)

                frame = read_video_frame(
                    video_path,
                    frame_index,
                )

                result = estimate_pose(frame)

                verify_evidence(evidence)

                # Store only the latest pose result
                # to limit session memory usage.

                for key in list(st.session_state.keys()):
                    if key.startswith("pose_result_"):
                        del st.session_state[key]

                st.session_state[result_key] = {
                    "frame": frame,
                    "result": result,
                }

            st.success("Pose analysis completed.")

        except Exception as exc:
            st.error(f"Pose analysis failed: {exc}")
            return

    saved = st.session_state.get(result_key)

    if saved is None:
        st.caption(
            "Run analysis to inspect the selected frame."
        )
        return

    frame = saved["frame"]
    result = saved["result"]

    person_count = result["person_count"]

    if person_count == 0:

        st.warning(
            "No person detected in the selected frame. "
            "Try a different frame with better visibility."
        )

        st.image(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            caption="Selected video frame",
        )

        return

    # Individual person selection

    person_index = st.selectbox(
        "Inspect detected person",
        options=list(range(person_count)),
        format_func=lambda i: f"Person {i + 1}",
        key=f"pose_person_{case_id}_{frame_index}",
    )

    selected_result = {
        "person_count": 1,
        "keypoints": result["keypoints"][
            person_index:person_index + 1
        ],
        "scores": result["scores"][
            person_index:person_index + 1
        ],
    }

    scores = result["scores"][person_index]

    valid_count = int(
        np.sum(scores >= KEYPOINT_THRESHOLD)
    )

    coverage = valid_count / TOTAL_KEYPOINTS

    # Summary metrics

    columns = st.columns(4)

    columns[0].metric(
        "Persons detected",
        person_count,
        border=True,
    )

    columns[1].metric(
        "Visible landmarks",
        f"{valid_count}/133",
        border=True,
    )

    columns[2].metric(
        "Keypoint coverage",
        f"{coverage:.2%}",
        border=True,
    )

    columns[3].metric(
        "Processing time",
        f"{result['processing_time_seconds']:.2f}s",
        border=True,
    )

    # Skeleton visualization

    overlay = render_skeleton(
        frame,
        selected_result,
    )

    skeleton_only = render_skeleton(
        frame,
        selected_result,
        black_background=True,
    )

    st.subheader("Geometric evidence")

    a, b, c = st.columns(3)

    with a:
        st.image(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            caption="Original frame",
            width="stretch",
        )

    with b:
        st.image(
            cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
            caption="Skeleton overlay",
            width="stretch",
        )

    with c:
        st.image(
            cv2.cvtColor(
                skeleton_only,
                cv2.COLOR_BGR2RGB,
            ),
            caption="Skeleton representation",
            width="stretch",
        )

    # Anatomical coverage

    st.subheader("Anatomical landmark coverage")

    group_coverage = calculate_keypoint_coverage(scores)

    rows = []

    for name, values in group_coverage.items():

        label = name.replace("_", " ").title()

        detected = values["detected_keypoints"]
        total = values["total_keypoints"]
        ratio = values["coverage"]

        st.write(f"{label}: {detected}/{total}")
        st.progress(
            float(ratio),
            text=f"{ratio:.2%} coverage",
        )

        rows.append({
            "Anatomical region": label,
            "Expected keypoints": total,
            "Visible keypoints": detected,
            "Coverage (%)": round(ratio * 100, 2),
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
    )

    st.caption(
        f"Landmark confidence threshold: "
        f"{KEYPOINT_THRESHOLD}. "
        "Coverage measures available landmarks, "
        "not pose accuracy or manipulation probability."
    )

    if coverage < 0.5:
        st.warning(
            "Limited anatomical visibility. "
            "Consider another frame for geometric inspection."
        )

    # Export geometric evidence

    st.subheader("Export geometric evidence")

    payload = {
        "evidence_id": case_id,
        "sha256": digest,
        "video_name": evidence["original_filename"],
        "frame_index": frame_index,
        "timestamp_seconds": timestamp,
        "model": "RTMW",
        "person_count": person_count,
        "selected_person": person_index + 1,
        "confidence_threshold": KEYPOINT_THRESHOLD,
        "visible_keypoints": valid_count,
        "keypoint_coverage": coverage,
        "processing_time_seconds":
            result["processing_time_seconds"],
        "anatomical_coverage": group_coverage,
        "keypoints":
            result["keypoints"][person_index].tolist(),
        "confidence_scores": scores.tolist(),
        "validation_status":
            "Preliminary landmark extraction only",
    }

    left, right = st.columns(2)

    with left:

        success, encoded = cv2.imencode(".png", overlay)

        if success:
            st.download_button(
                "Download skeleton overlay",
                data=encoded.tobytes(),
                file_name=(
                    f"{case_id}_frame_{frame_index}_"
                    f"person_{person_index + 1}_pose.png"
                ),
                mime="image/png",
                width="stretch",
            )

    with right:

        st.download_button(
            "Download keypoint JSON",
            data=json.dumps(payload, indent=2),
            file_name=(
                f"{case_id}_frame_{frame_index}_"
                f"person_{person_index + 1}_pose.json"
            ),
            mime="application/json",
            width="stretch",
        )

    st.divider()

    st.caption(
        "POSETRUST / PRELIMINARY GEOMETRIC EVIDENCE"
    )
