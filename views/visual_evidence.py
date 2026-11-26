"""
PoseTrust - Visual Evidence Dashboard
"""

from pathlib import Path

import hashlib
import json
import tempfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from PIL import Image

from modules.video_analysis import analyze_video
from modules.fft_features import compute_fft_spectrum


# -------------------------------------------------
# Visualization theme
# -------------------------------------------------

STORMY = "#494E6B"
CLOUD = "#98878F"
SUNSET = "#985E6D"
EVENING = "#191F32"
MOONLIGHT = "#E8E3EA"


# -------------------------------------------------
# Frequency spectrum visualization
# -------------------------------------------------

def render_frequency_evidence(previews):

    st.subheader("Frequency-Domain Evidence")

    st.caption(
        "Visualize spectral characteristics of "
        "the extracted facial evidence."
    )

    if not previews:
        st.warning("No facial evidence available.")
        return

    selected_index = st.selectbox(

        "Select a sampled frame",

        options=list(range(len(previews))),

        format_func=lambda index: (
            f"Frame {previews[index]['frame_index']} "
            f"| {previews[index]['timestamp_seconds']:.2f}s"
        ),

        key="fft_frame_selection"

    )

    preview = previews[selected_index]

    image = Image.fromarray(
        preview["face"]
    )

    spectrum = compute_fft_spectrum(image)

    fig, axes = plt.subplots(

        1, 3,

        figsize=(12, 4),

        facecolor=EVENING

    )

    axes[0].imshow(image)

    axes[0].set_title(
        "Extracted Face",
        color=MOONLIGHT
    )

    axes[1].imshow(

        spectrum["gray"],

        cmap="gray"

    )

    axes[1].set_title(
        "Grayscale Representation",
        color=MOONLIGHT
    )

    axes[2].imshow(

        spectrum["log_magnitude"],

        cmap="magma"

    )

    axes[2].set_title(
        "2D FFT Log Spectrum",
        color=MOONLIGHT
    )

    for axis in axes:
        axis.axis("off")

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(

        "The FFT spectrum shows the distribution "
        "of spatial frequency information. "
        "Spectral patterns alone do not establish "
        "whether an image is manipulated."

    )


# -------------------------------------------------
# Main Visual Evidence page
# -------------------------------------------------

def render_visual_evidence():

    st.title("Visual Evidence Analysis")

    st.caption(

        "Spatial and frequency-domain "
        "deepfake investigation"

    )

    st.info(

        "PoseTrust analyzes sampled facial images "
        "using four visual classification models. "
        "Results provide experimental visual evidence, "
        "not definitive video authentication."

    )


    # ---------------------------------------------
    # Video upload
    # ---------------------------------------------

    uploaded_video = st.file_uploader(

        "Upload video evidence",

        type=["mp4", "mov", "avi", "mkv"],

        key="visual_video_upload"

    )

    if uploaded_video is None:

        st.info("Upload a video to begin analysis.")

        return

    video_bytes = uploaded_video.getvalue()

    video_hash = hashlib.sha256(
        video_bytes
    ).hexdigest()

    st.video(video_bytes)

    with st.expander("Evidence Fingerprint"):

        st.write("SHA-256")

        st.code(
            video_hash,
            language=None
        )


    # ---------------------------------------------
    # Analysis configuration
    # ---------------------------------------------

    st.subheader("Analysis Configuration")

    col1, col2 = st.columns(2)

    with col1:

        sample_count = st.slider(

            "Number of sampled frames",

            min_value=3,

            max_value=20,

            value=10

        )

    with col2:

        research_mode = st.toggle(

            "Enable ViT + FFT research models",

            value=True

        )

        st.caption(

            "Disable for faster "
            "EfficientNet-only analysis."

        )

    analysis_key = (

        video_hash,

        sample_count,

        research_mode

    )


    # ---------------------------------------------
    # Execute video analysis
    # ---------------------------------------------

    if st.button(

        "Analyze Visual Evidence",

        type="primary",

        use_container_width=True

    ):

        st.session_state.pop(
            "visual_analysis_result",
            None
        )

        st.session_state.pop(
            "visual_analysis_key",
            None
        )

        progress = st.progress(

            0,

            text="Initializing visual analysis..."

        )

        def update_progress(value):

            progress.progress(

                float(value),

                text=(
                    f"Analyzing sampled frames "
                    f"({value:.0%})"
                )

            )

        try:

            with tempfile.TemporaryDirectory() as temp:

                video_path = (

                    Path(temp)

                    / (

                        "evidence"

                        + Path(
                            uploaded_video.name
                        ).suffix

                    )

                )

                video_path.write_bytes(
                    video_bytes
                )

                result = analyze_video(

                    video_path,

                    sample_count=sample_count,

                    include_research_models=research_mode,

                    progress_callback=update_progress

                )

                result["video_name"] = (
                    uploaded_video.name
                )

                result["sha256"] = video_hash

            st.session_state[
                "visual_analysis_result"
            ] = result

            st.session_state[
                "visual_analysis_key"
            ] = analysis_key

            progress.empty()

            st.success(
                "Visual analysis completed."
            )

        except Exception as error:

            progress.empty()

            st.exception(error)

            return


    # ---------------------------------------------
    # Recover completed analysis
    # ---------------------------------------------

    if st.session_state.get(
        "visual_analysis_key"
    ) != analysis_key:

        return

    result = st.session_state[
        "visual_analysis_result"
    ]


    # ---------------------------------------------
    # Investigation summary
    # ---------------------------------------------

    st.divider()

    st.subheader("Investigation Summary")

    columns = st.columns(4)

    columns[0].metric(

        "Sampled Frames",

        result["sampled_frames"]

    )

    columns[1].metric(

        "Valid Face Frames",

        result["valid_face_frames"]

    )

    columns[2].metric(

        "Face Coverage",

        f"{result['face_coverage']:.1%}"

    )

    columns[3].metric(

        "Processing Time",

        f"{result['processing_time_seconds']:.2f}s"

    )


    # ---------------------------------------------
    # Preliminary assessment
    # ---------------------------------------------

    assessment = result["assessment"]

    if assessment == "Insufficient visual evidence":

        st.warning(assessment)

    elif assessment == "Potential manipulation indicators":

        st.warning(assessment)

    else:

        st.info(assessment)

    st.caption(

        "Preliminary assessment based on sampled "
        "EfficientNet frame scores. The aggregation "
        "rule has not been validated at video level."

    )


    # ---------------------------------------------
    # Evidence quality warnings
    # ---------------------------------------------

    if result["low_quality_frames"]:

        st.warning(

            f"{result['low_quality_frames']} "
            "analyzed frames have low sharpness."

        )

    if result["skipped_frames"]:

        st.warning(

            f"{result['skipped_frames']} "
            "frames could not be analyzed."

        )

    if result["multiple_face_frames"]:

        st.warning(

            "Multiple faces were detected in "
            "some frames. Only the largest "
            "face was analyzed."

        )


    # ---------------------------------------------
    # Model-level visual evidence
    # ---------------------------------------------

    st.subheader("Model-Level Visual Evidence")

    summaries = result["model_summary"]

    if summaries:

        model_columns = st.columns(
            len(summaries)
        )

        for column, summary in zip(

            model_columns,

            summaries.values()

        ):

            column.metric(

                summary["model"],

                f"{summary['mean_fake_score']:.2%}"

            )

            column.caption("Mean fake score")

            column.write(

                f"{summary['fake_predicted_frames']}"
                f"/{summary['analyzed_frames']} "
                "frames predicted fake"

            )


        # Model disagreement warning

        mean_scores = [

            summary["mean_fake_score"]

            for summary in summaries.values()

        ]

        if (

            min(mean_scores) < 0.5

            and max(mean_scores) >= 0.5

        ):

            st.warning(

                "Model disagreement detected. "
                "Visual evidence is inconclusive "
                "and requires further investigation."

            )


        # Model comparison chart

        comparison_df = pd.DataFrame([

            {

                "Model": summary["model"],

                "Mean Fake Score":
                    summary["mean_fake_score"]

            }

            for summary in summaries.values()

        ])

        st.bar_chart(

            comparison_df.set_index("Model")

        )

    st.caption(

        "Model scores are not calibrated "
        "probabilities of video manipulation."

    )


    # ---------------------------------------------
    # Temporal visual evidence
    # ---------------------------------------------

    st.subheader("Temporal Visual Scores")

    rows = []

    for frame in result["frame_results"]:

        if frame["status"] != "analyzed":

            continue

        row = {

            "Frame": frame["frame_index"],

            "Timestamp (s)":
                frame["timestamp_seconds"],

            "Sharpness":
                frame["blur_score"]

        }

        for key, prediction in frame[
            "predictions"
        ].items():

            row[key] = prediction["fake_score"]

        rows.append(row)

    if rows:

        dataframe = pd.DataFrame(rows)

        score_columns = [

            column

            for column in [

                "efficientnet",

                "vit",

                "fft",

                "fusion"

            ]

            if column in dataframe.columns

        ]

        st.line_chart(

            dataframe.set_index(

                "Timestamp (s)"

            )[score_columns]

        )

        with st.expander(
            "View Frame-Level Analysis"
        ):

            st.dataframe(

                dataframe,

                use_container_width=True

            )


    # ---------------------------------------------
    # Extracted face gallery
    # ---------------------------------------------

    st.subheader("Extracted Facial Evidence")

    previews = result["previews"]

    for start in range(

        0, min(len(previews), 12), 3

    ):

        columns = st.columns(3)

        for column, preview in zip(

            columns,

            previews[start:start + 3]

        ):

            with column:

                st.image(

                    preview["image"],

                    caption=(

                        f"Frame "
                        f"{preview['frame_index']} "
                        f"| "
                        f"{preview['timestamp_seconds']:.2f}s"

                    ),

                    use_container_width=True

                )

                st.image(

                    preview["face"],

                    caption=(

                        "EfficientNet: "

                        f"{preview['prediction']}"

                    ),

                    width=128

                )


    # ---------------------------------------------
    # FFT frequency evidence
    # ---------------------------------------------

    st.divider()

    render_frequency_evidence(previews)


    # ---------------------------------------------
    # Downloadable evidence report
    # ---------------------------------------------

    st.divider()

    st.subheader("Export Visual Evidence")

    report = {

        key: value

        for key, value in result.items()

        if key != "previews"

    }

    report["limitations"] = [

        "Image-level models evaluated "
        "on a single preprocessed dataset.",

        "Video-level score aggregation "
        "has not been validated.",

        "Model scores are not calibrated "
        "forensic probabilities.",

        "CPU ViT and reconstructed FFT "
        "numerical parity remain unverified.",

        "Largest-face selection does not "
        "establish identity consistency.",

        "Pose and audio evidence are not "
        "included in this report."

    ]

    st.download_button(

        "Download Visual Evidence Report",

        data=json.dumps(
            report,
            indent=4
        ),

        file_name="posetrust_visual_evidence.json",

        mime="application/json",

        use_container_width=True

    )