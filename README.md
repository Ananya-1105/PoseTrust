
# PoseTrust

## Explainable Audio-Visual Deepfake Detection Using Whole-Body Pose Dynamics for Forensic Video Authentication

![Version](https://img.shields.io/badge/Version-0.1.0-green)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-red)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

## Project Overview

PoseTrust is a research-oriented multimodal deepfake detection
framework that aims to identify manipulated videos by combining
visual appearance, whole-body pose dynamics and audio-visual
consistency.

The system is designed to provide explainable forensic evidence
rather than relying solely on binary real/fake classification.

## Proposed Architecture

| Component | Technology |
|---|---|
| Visual Intelligence | Vision Transformer and FFT |
| Baseline Model | EfficientNet-B0 |
| Whole-Body Pose Estimation | RTMPose / DWPose |
| Temporal Pose Analysis | ST-GCN |
| Audio Intelligence | WavLM |
| Audio-Visual Consistency | Lip-Voice Synchronization |
| Multimodal Fusion | Cross-Modal Attention |
| Explainable AI | Integrated Gradients and Attention Rollout |
| Evidence Integrity | SHA-256 |

## Current Implementation

Version 0.1.0 includes:

- Custom Twilight Glass user interface
- Modular application architecture
- Video evidence upload
- Unique evidence ID generation
- Original video preservation
- SHA-256 integrity verification
- Video metadata extraction
- Sample-frame extraction
- JSON evidence records
- CPU-compatible PyTorch environment

Deepfake detection models have not yet been trained or integrated.

## Technology Stack

- Python 3.11
- Streamlit
- OpenCV
- PyTorch
- TorchVision
- NumPy
- Pandas
- Pillow
- Plotly
- Custom CSS

## Project Structure

    PoseTrust/
    ├── .streamlit/
    │   └── config.toml
    ├── assets/
    │   └── style.css
    ├── modules/
    │   ├── __init__.py
    │   ├── evidence.py
    │   └── preprocessing.py
    ├── views/
    │   ├── __init__.py
    │   └── investigation.py
    ├── app.py
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Installation

Create a virtual environment:

    python -m venv .venv

Activate the environment on Windows:

    .venv\Scripts\activate

Install CPU-compatible PyTorch:

    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

Install application dependencies:

    python -m pip install streamlit opencv-python numpy pandas pillow plotly

## Run the Application

    python -m streamlit run app.py

Open http://localhost:8501 in your browser.

## Development Roadmap

- [x] Development environment setup
- [x] Website development
- [x] Video evidence registration
- [x] SHA-256 integrity verification
- [x] Metadata extraction
- [x] Sample-frame extraction
- [x] Initial functional testing
- [x] PyTorch CPU installation
- [ ] Google Colab environment setup
- [ ] Dataset preparation
- [ ] EfficientNet-B0 baseline training
- [ ] Vision Transformer and FFT
- [ ] Whole-body pose estimation
- [ ] ST-GCN implementation
- [ ] WavLM audio analysis
- [ ] Audio-visual synchronization
- [ ] Multimodal fusion
- [ ] Explainable AI
- [ ] Forensic report generation
- [ ] Research evaluation

## Planned Research Datasets

- Celeb-DF v2
- FakeAVCeleb
- AV-Deepfake1M

## Limitations

The current version performs evidence registration and video
preprocessing only.

SHA-256 verifies file integrity, not video authenticity.

Deepfake classification and research performance evaluation
are planned for subsequent development milestones.

## Academic Information

Capstone Project
Department of Computer Science and Engineering
KL University

## Version History

### v0.1.0 - 25 November 2026

Application foundation and video evidence preprocessing.
