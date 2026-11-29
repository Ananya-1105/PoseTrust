
# PoseTrust

## Explainable Audio-Visual Deepfake Detection Using Whole-Body Pose Dynamics for Forensic Video Authentication

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange)
![Status](https://img.shields.io/badge/Status-CP--I_Prototype-green)

## Project Overview

PoseTrust is a research-oriented forensic investigation
framework designed to investigate deepfake videos using
visual, spectral, geometric and proposed audio-visual
representations.

The current CP-I implementation provides visual deepfake
classification, evidence integrity verification,
explainability and preliminary whole-body pose estimation.

## Current Features

- Video evidence registration and preservation
- SHA-256 integrity verification
- Duplicate evidence detection
- Video metadata and frame extraction
- YuNet facial region detection
- EfficientNet-B0 deepfake classification
- Vision Transformer feature extraction
- FFT frequency-domain analysis
- Spatial-frequency feature fusion
- Interactive visual investigation dashboard
- Grad-CAM explainability
- RTMW whole-body pose estimation
- Skeleton visualization and landmark coverage
- Geometric evidence export
- PDF and JSON investigation reports

## Research Results

The corrected dataset contains 55,118 facial images.

| Partition | Images |
|---|---:|
| Training | 38,588 |
| Validation | 11,016 |
| Testing | 5,514 |

### Test Performance

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| EfficientNet-B0 | 97.71% | 97.06% |
| Frozen ViT-B/16 | 83.51% | 80.82% |
| FFT-only | 76.30% | 72.17% |
| ViT + FFT | 84.64% | 81.95% |

These results represent image-level classification,
not validated video-level detection accuracy.

The observed fusion improvement over ViT alone is
not statistically conclusive.

## Technology Stack

- Python 3.11
- PyTorch and TorchVision
- Streamlit
- OpenCV
- NumPy and SciPy
- Scikit-learn
- RTMLib and ONNX Runtime
- Plotly and Matplotlib
- ReportLab

## Project Structure

    PoseTrust/
    ├── .streamlit/
    ├── assets/
    ├── deployment/
    │   └── visual/
    │       └── v1.0/
    ├── modules/
    ├── views/
    ├── uploads/
    ├── outputs/
    ├── app.py
    ├── requirements.txt
    ├── requirements-lock-windows.txt
    └── README.md

Deployment assets are distributed separately.
Uploads and outputs are local runtime directories.

## Installation

### 1. Clone the repository

    git clone https://github.com/Ananya-1105/PoseTrust.git
    cd PoseTrust

Repository access is restricted to authorized collaborators.

### 2. Create a virtual environment

    python -m venv .venv

### 3. Activate the environment on Windows

    .\.venv\Scripts\Activate.ps1

### 4. Install dependencies

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

### 5. Configure model assets

Obtain PoseTrust_Deployment_v1.0.zip from the
shared team resources.

Extract it into the project root so that the
following directory exists:

    deployment/visual/v1.0/

Do not modify the internal model directory structure.

### 6. Verify model assets

    python -m modules.model_registry

Expected verification:

    Verified Artifacts: 53
    Failed Artifacts: 0
    Deployment Integrity: PASSED
    Local Model Registry: READY

### 7. Run PoseTrust

    python -m streamlit run app.py

Open:

http://localhost:8501

The first pose estimation run may require an internet
connection to obtain pretrained RTMLib model assets.

## Application Workflow

1. Register a video under New Investigation.
2. Select the registered evidence.
3. Run Visual Evidence analysis.
4. Inspect model scores and frequency spectra.
5. Examine Grad-CAM attribution.
6. Run preliminary Pose Dynamics analysis.
7. Generate and download investigation reports.

## CP-I Development Status

- [x] Literature review
- [x] Dataset preparation and leakage correction
- [x] EfficientNet-B0 baseline
- [x] ViT feature extraction
- [x] FFT feature extraction
- [x] Spatial-frequency fusion
- [x] Comparative model evaluation
- [x] Evidence integrity verification
- [x] Visual investigation interface
- [x] Preliminary whole-body pose estimation
- [x] Grad-CAM functional demonstration
- [x] Visual PDF reporting
- [ ] Temporal pose modelling
- [ ] Audio feature extraction
- [ ] Audio-visual synchronization
- [ ] Trained multimodal fusion
- [ ] Cross-dataset validation

## Limitations

- Model scores are not calibrated forensic probabilities.
- SHA-256 verifies file integrity, not authenticity.
- Pose estimation extracts landmarks but does not
  currently classify deepfakes using motion.
- Grad-CAM highlights model attribution, not confirmed
  manipulated regions.
- Pose and Grad-CAM outputs are separate from the
  current visual PDF report.
- Video-level and cross-dataset validation remain pending.
- The current system is an academic research prototype,
  not a certified forensic authentication tool.

## Academic Information

Capstone Project-I
Academic Year: 2026-2027
Department of Computer Science and Engineering
Specialization: AI Systems for Visual Intelligence
KL University

Project ID: KLCAP-2026-CYBER-05

## Dataset Attribution

Celeb-DF Preprocessed

https://www.kaggle.com/datasets/amanrawat001/celeb-df-preprocessed

Dataset and pretrained model usage remain subject to
their respective licensing conditions.

## Version History

### v0.4.0 - CP-I Review Release

Visual investigation, comparative classification,
whole-body pose extraction, explainability and
forensic report generation.

### v0.1.0 - Application Foundation

Evidence registration, integrity verification and
video preprocessing.
