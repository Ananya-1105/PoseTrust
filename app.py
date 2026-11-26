
from pathlib import Path

import streamlit as st

from views.investigation import show_investigation
from views.visual_evidence import render_visual_evidence


# =================================================
# Application configuration
# =================================================

st.set_page_config(
    page_title="PoseTrust | Forensic Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =================================================
# Load custom CSS
# =================================================

BASE_DIR = Path(__file__).resolve().parent

CSS_FILE = BASE_DIR / "assets" / "style.css"

if CSS_FILE.exists():

    css = CSS_FILE.read_text(encoding="utf-8-sig")

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )


# =================================================
# Sidebar navigation
# =================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand-title">POSETRUST</div>
        <div class="brand-subtitle">
            FORENSIC INTELLIGENCE
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    selected_page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "New Investigation",
            "Visual Evidence",
            "Pose Dynamics",
            "Audio Evidence",
            "Multimodal Fusion",
            "Explainability",
            "Forensic Reports",
            "Model Evaluation"
        ]
    )

    st.divider()

    st.caption("Research Prototype")
    st.caption("Version 0.2.0")

    st.success("Visual Detection Integrated")

    st.caption("Execution Device: CPU")


# =================================================
# Reusable glass card component
# =================================================

def glass_card(number, title, description, model):

    st.html(f"""
        <div class="glass-card">

            <div class="card-number">
                {number}
            </div>

            <div class="card-title">
                {title}
            </div>

            <div class="card-description">
                {description}
            </div>

            <div class="card-model">
                {model}
            </div>

        </div>
    """)


# =================================================
# Overview page
# =================================================

if selected_page == "Overview":

    st.html("""
        <div class="hero-section">

            <div class="hero-label">
                EXPLAINABLE MULTIMODAL INTELLIGENCE
            </div>

            <div class="hero-title">
                Beyond what meets the eye.
            </div>

            <div class="hero-description">
                PoseTrust is an explainable AI research
                platform designed for forensic video
                authentication through the combined
                analysis of facial appearance,
                whole-body motion and audio-visual
                consistency.
            </div>

        </div>
    """)

    st.divider()

    # ---------------------------------------------
    # Research metrics
    # ---------------------------------------------

    st.subheader("Visual Research Performance")

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric(
        "EfficientNet Accuracy",
        "97.71%"
    )

    metric2.metric(
        "Fusion Accuracy",
        "84.64%"
    )

    metric3.metric(
        "Fusion Macro F1",
        "81.95%"
    )

    metric4.metric(
        "Evaluated Models",
        "4"
    )

    st.caption(
        "Research results obtained from 5,514 "
        "held-out facial images. These measurements "
        "do not represent video-level detection accuracy."
    )

    st.divider()

    # ---------------------------------------------
    # Three evidence streams
    # ---------------------------------------------

    st.subheader(
        "Three complementary evidence streams"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        glass_card(
            "01 / VISUAL",
            "Visual Intelligence",
            "Examine facial textures, synthesis "
            "artifacts and frequency characteristics "
            "using four evaluated visual models.",
            "INTEGRATED: EFFICIENTNET + VIT + FFT"
        )

    with col2:

        glass_card(
            "02 / POSE",
            "Motion Intelligence",
            "Analyze whole-body keypoints, joint "
            "trajectories and temporal dynamics.",
            "PLANNED: RTMPOSE + ST-GCN"
        )

    with col3:

        glass_card(
            "03 / AUDIO",
            "Audio Intelligence",
            "Examine speech representations "
            "and audio-visual synchronization.",
            "PLANNED: WAVLM + AV MATCHING"
        )

    st.write("")

    # ---------------------------------------------
    # Research capabilities
    # ---------------------------------------------

    st.subheader("Research capabilities")

    col4, col5, col6 = st.columns(3)

    with col4:

        glass_card(
            "04 / FUSION",
            "Cross-Modal Fusion",
            "Combine visual, pose and audio "
            "features into a unified representation.",
            "PLANNED: CROSS-MODAL ATTENTION"
        )

    with col5:

        glass_card(
            "05 / XAI",
            "Explainable AI",
            "Investigate influential facial regions, "
            "frequency representations and future "
            "multimodal explanations.",
            "IN PROGRESS: VISUAL EXPLAINABILITY"
        )

    with col6:

        glass_card(
            "06 / FORENSICS",
            "Evidence Integrity",
            "Maintain traceable evidence fingerprints "
            "and generate downloadable investigation "
            "records.",
            "IMPLEMENTED: SHA-256"
        )

    st.write("")

    st.success(
        "Visual deepfake detection models are "
        "integrated into the local application."
    )

    st.info(
        "The current prototype supports sampled-frame "
        "visual analysis. Pose dynamics, audio analysis "
        "and full multimodal authentication remain "
        "under development."
    )


# =================================================
# New investigation page
# =================================================

elif selected_page == "New Investigation":

    show_investigation()


# =================================================
# Visual Evidence page
# =================================================

elif selected_page == "Visual Evidence":

    render_visual_evidence()


# =================================================
# Remaining analysis pages
# =================================================

else:

    st.title(selected_page)

    descriptions = {

        "Pose Dynamics":
            "Whole-body pose and temporal movement analysis.",

        "Audio Evidence":
            "Speech features and audio-visual consistency.",

        "Multimodal Fusion":
            "Cross-modal attention and feature fusion.",

        "Explainability":
            "Frame, joint and audio-level explanations.",

        "Forensic Reports":
            "Evidence records and downloadable reports.",

        "Model Evaluation":
            "Performance metrics and ablation studies."
    }

    st.write(
        descriptions.get(selected_page, "")
    )

    st.info(
        "This module is under development."
    )


# =================================================
# Footer
# =================================================

st.markdown(
    """
    <div class="footer">
        POSETRUST · FORENSIC VIDEO AUTHENTICATION
        <br>
        RESEARCH EDITION 2026
    </div>
    """,
    unsafe_allow_html=True
)
