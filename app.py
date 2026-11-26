
from pathlib import Path
import streamlit as st
from views.investigation import show_investigation
# Application configuration

st.set_page_config(
    page_title="PoseTrust | Forensic Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS

BASE_DIR = Path(__file__).resolve().parent
CSS_FILE = BASE_DIR / "assets" / "style.css"

if CSS_FILE.exists():
    css = CSS_FILE.read_text(encoding="utf-8-sig")

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )

# Sidebar navigation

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
    st.caption("Version 0.1.0")


# Reusable glass card component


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


# Overview page

if selected_page == "Overview":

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
                    platform for forensic video authentication
                    through the combined analysis of facial
                    appearance, whole-body motion and
                    audio-visual consistency.
                </div>

            </div>
        """)

        st.divider()

    st.subheader("Three complementary evidence streams")

    col1, col2, col3 = st.columns(3)

    with col1:
        glass_card(
            "01 / VISUAL",
            "Visual Intelligence",
            "Examine facial textures, synthesis "
            "artifacts and frequency inconsistencies.",
            "PLANNED: VIT + FFT"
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
            "Identify influential frames, body "
            "joints and audio segments.",
            "PLANNED: INTEGRATED GRADIENTS"
        )

    with col6:
        glass_card(
            "06 / FORENSICS",
            "Evidence Integrity",
            "Maintain traceable evidence records "
            "and generate forensic reports.",
            "PLANNED: SHA-256 + REPORTING"
        )

    st.write("")

    st.info(
        "Research prototype: AI detection "
        "models are not yet integrated."
    )


# New investigation page

elif selected_page == "New Investigation":

    show_investigation()

# Other analysis pages

else:

    st.title(selected_page)

    descriptions = {
        "Visual Evidence":
            "Facial appearance and manipulation artifacts.",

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

    st.write(descriptions.get(selected_page, ""))

    st.info("This module is under development.")


# Footer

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
