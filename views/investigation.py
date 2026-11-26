
import json
import streamlit as st

from modules.evidence import register_evidence

from modules.preprocessing import (
    extract_video_metadata,
    extract_sample_frames
)


def format_value(value, suffix=""):

    if value is None:
        return "Unavailable"

    return f"{value}{suffix}"


def show_investigation():

    st.title("New Investigation")

    st.caption(
        "Import and prepare video evidence "
        "for multimodal forensic authentication."
    )

    uploaded_video = st.file_uploader(
        "Upload evidence video",
        type=["mp4", "mov", "avi", "mkv"],
        key="evidence_uploader"
    )

    if uploaded_video is not None:

        st.write(
            "Selected file:",
            uploaded_video.name
        )

        st.write(
            "File size:",
            f"{uploaded_video.size / (1024 ** 2):.2f} MB"
        )

        if st.button(
            "Register & Process Evidence",
            use_container_width=True
        ):

            # Clear previous investigation
            st.session_state.pop(
                "investigation", None
            )

            try:

                with st.spinner(
                    "Registering and processing evidence..."
                ):

                    evidence = register_evidence(
                        uploaded_video
                    )

                    metadata = extract_video_metadata(
                        evidence["stored_path"]
                    )

                    frames = extract_sample_frames(
                        evidence["stored_path"],
                        evidence["evidence_id"],
                        number_of_frames=10
                    )

                    st.session_state["investigation"] = {

                        "evidence": evidence,

                        "metadata": metadata,

                        "frames": frames

                    }

                st.success(
                    "Evidence preprocessing completed."
                )

            except Exception as error:

                st.error(
                    f"Processing failed: {error}"
                )

    # Display registered investigation
    investigation = st.session_state.get(
        "investigation"
    )

    if investigation is None:

        st.info(
            "Upload and register a video "
            "to begin the investigation."
        )

        return

    evidence = investigation["evidence"]

    metadata = investigation["metadata"]

    frames = investigation["frames"]

    st.divider()

    st.subheader("Investigation Details")

    st.caption(
        f"Evidence ID: {evidence['evidence_id']}"
    )

    st.caption(
        f"Registered file: "
        f"{evidence['original_filename']}"
    )

    # Video and metadata
    video_col, metadata_col = st.columns([3, 2])

    with video_col:

        st.subheader("Original Video")

        st.video(evidence["stored_path"])

        st.caption(
            "Original evidence preserved without "
            "modification. Browser playback depends "
            "on the video codec."
        )

    with metadata_col:

        st.subheader("Video Metadata")

        st.metric(
            "Duration",
            format_value(
                metadata["duration_seconds"],
                " sec"
            )
        )

        st.metric(
            "Resolution",
            metadata["resolution"]
        )

        st.metric(
            "Frame Rate",
            format_value(metadata["fps"], " FPS")
        )

        st.metric(
            "Total Frames",
            metadata["total_frames"]
        )

    st.divider()

    # Forensic evidence information
    st.subheader("Evidence Integrity")

    if evidence["integrity_verified"]:

        st.success(
            "SHA-256 integrity verification passed."
        )

    else:

        st.error(
            "Evidence integrity verification failed."
        )

    st.caption("Original Evidence SHA-256")

    st.code(
        evidence["sha256"],
        language="text"
    )

    st.write(
        "Registration time (UTC):",
        evidence["registered_at_utc"]
    )

    st.caption(
        "File integrity does not establish "
        "video authenticity."
    )

    st.download_button(

        label="Download Evidence Record",

        data=json.dumps(
            {
                "evidence": evidence,
                "metadata": metadata
            },
            indent=4
        ),

        file_name=(
            f"{evidence['evidence_id']}.json"
        ),

        mime="application/json"

    )

    st.divider()

    # Extracted video frames
    st.subheader("Extracted Sample Frames")

    st.caption(
        f"{len(frames)} preview frames extracted."
    )

    for start in range(0, len(frames), 5):

        columns = st.columns(5)

        for column, frame in zip(
            columns,
            frames[start:start + 5]
        ):

            timestamp = format_value(
                frame["timestamp_seconds"], " s"
            )

            with column:

                st.image(

                    frame["frame_path"],

                    caption=(
                        f"Frame {frame['frame_number']} "
                        f"| {timestamp}"
                    ),

                    use_container_width=True

                )

    st.divider()

    st.subheader("Analysis Status")

    st.info(
        "Video preprocessing is complete. "
        "Visual, pose and audio detection models "
        "are not yet connected."
    )
