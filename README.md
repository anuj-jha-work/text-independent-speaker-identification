<div align="center">

# 🎙️ Text-Independent Speaker Identification

### MFCC baselines vs. WavLM speech representations for session-disjoint speaker biometrics

<a href="https://speaker-identification-anuj.streamlit.app/">
  <img src="https://img.shields.io/badge/Live%20Demo-Open%20Streamlit%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open the live Streamlit demo">
</a>

<br><br>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PyTorch and Transformers](https://img.shields.io/badge/PyTorch%20%7C%20Transformers-WavLM-EE4C2C?logo=pytorch&logoColor=white)](https://huggingface.co/microsoft/wavlm-base-plus)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-RBF%20SVM-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## Project Overview

An interactive, closed-set speaker identification system that compares two approaches to text-independent voice biometrics:

1. **MFCC + SVM** — a compact, classical acoustic-feature baseline.
2. **WavLM Layer 5 + SVM** — self-supervised speech representations from Microsoft's `microsoft/wavlm-base-plus` model.

The evaluation uses a reproducible 50-speaker subset of VoxCeleb1 with a **video-disjoint** train/test split, keeping all recordings from each source video in one partition. The Streamlit app accepts WAV uploads and presents both predictions, confidence scores, and top candidates.

## Highlights

- **Dual-model inference:** Compare a 160-dimensional MFCC pipeline with 768-dimensional WavLM Layer 5 embeddings.
- **Text-independent identification:** Predict among 50 enrolled speakers without requiring a fixed phrase.
- **Interactive demo:** Upload a WAV file for on-demand analysis in Streamlit. The current interface supports file upload, not microphone recording.
- **Research-backed evaluation:** Reports group cross-validation and held-out test results on a video-disjoint split.
- **Reproducible artifacts:** Includes trained classifiers, result summaries, manifests, and scripts for data preparation and evaluation.

## System Architecture

```mermaid
flowchart LR
    A[WAV upload] --> B[Decode, mono, resample to 16 kHz]
    B --> C1[MFCC pipeline<br/>40 MFCC + delta + delta-delta<br/>Temporal statistics: 160-D]
    B --> C2[WavLM Base Plus<br/>Layer 5 hidden states<br/>Mean pooling: 768-D]
    C1 --> D1[StandardScaler + RBF SVM]
    C2 --> D2[StandardScaler + RBF SVM]
    D1 --> E[Speaker ID, confidence, top candidates]
    D2 --> E
    E --> F[Streamlit comparison view]
```

## Model Performance

Held-out closed-set identification results from the saved evaluation artifacts:

| Model | Representation | 3-fold group CV accuracy | Test accuracy | Test macro-F1 |
|---|---|---:|---:|---:|
| MFCC + SVM | 160-D MFCC, delta, and delta-delta statistics | 65.51% | 70.39% | 0.6371 |
| WavLM (`microsoft/wavlm-base-plus`) Layer 5 + SVM | 768-D mean-pooled hidden state | 94.42% | 97.42% | 0.9589 |

The held-out test set contains **1,513 recordings**. These are closed-set classification metrics; **EER is not reported** because this experiment does not evaluate open-set speaker verification.

Sources: [`results/mfcc_svm/metrics.json`](results/mfcc_svm/metrics.json) · [`results/wavlm_svm/metrics.json`](results/wavlm_svm/metrics.json)

## Dataset & Access

### Primary speaker corpus: VoxCeleb1 development subset

VoxCeleb1 is an in-the-wild corpus of text-independent celebrity speech utterances. Its identification split covers **1,251 speakers**. This project uses a reproducible **50-speaker subset** of the development data (`vox1_dev`):

| Property | Details |
|---|---|
| Full VoxCeleb1 identification split | 1,251 speakers |
| Project subset | 50 identities (`id10001`–`id10050`), 6,323 recordings |
| Project evaluation split | 4,810 train / 1,513 test |
| Split protocol | Video-disjoint; no source video crosses partitions |
| Audio processed by this project | WAV, mono, 16 kHz |

**Dataset links**

- [Official VoxCeleb Dataset Portal (Oxford VGG)](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html) — corpus details and terms. The portal currently states that VoxCeleb audio files are no longer available from that site.
- [Hugging Face mirror (quick access)](https://huggingface.co/datasets/ProgramComputer/voxceleb) — access requires signing in and accepting the dataset conditions. The mirror contains both VoxCeleb and VoxCeleb2; it is not the Oxford-hosted download, and the media remains subject to its original rights and the mirror's access terms.

The repository includes split manifests and metadata, **but no sample WAV/test audio or raw dataset archive**. To try the Streamlit app, provide a WAV file yourself; there is no one-click bundled audio sample.

### Auxiliary noise corpus: MUSAN

MUSAN is used only for noise-robustness experiments, not as the primary speaker dataset. The project download script specifies this direct archive:

[Download the MUSAN archive (`musan.tar.gz`)](https://openslr.trmal.net/resources/17/musan.tar.gz) · [`scripts/download_musan.py`](scripts/download_musan.py)

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/anuj-jha-work/text-independent-speaker-identification.git
cd text-independent-speaker-identification
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies and launch the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. It expects the trained classifier files under `results/`; the WavLM base model is fetched from Hugging Face when first needed. In the app, upload a WAV file to compare the two predictions.

## Project Structure

```text
.
├── app.py                         # Streamlit inference and comparison UI
├── requirements.txt               # Python dependencies
├── packages.txt                   # System packages for deployment
├── .streamlit/
│   └── config.toml
├── data/
│   └── manifests/                  # Speaker, split, and noise manifests; no audio
├── results/
│   ├── mfcc_svm/                   # MFCC classifier and metrics
│   ├── wavlm_svm/                  # WavLM classifier and metrics
│   ├── wavlm_layers/               # Layer-wise results
│   └── noise_robustness/           # Noise evaluation outputs
├── reports/                        # Classification reports and confusion matrices
├── scripts/                        # Dataset, feature, training, and evaluation tools
├── paper/
│   └── manuscript.tex              # LaTeX research manuscript
├── RESEARCH_PAPER_MANUSCRIPT.md
└── LICENSE
```

## Research & Collaboration

**Manuscript reference:** Jaiswal, N., et al. (October 2026). *Probing the Acoustic-Linguistic Hierarchy: Layer-Wise Self-Supervised Representations for Session-Disjoint, Noise-Robust Speaker Identification.* Project manuscript.

Read the [Markdown manuscript](RESEARCH_PAPER_MANUSCRIPT.md) or the [LaTeX version](paper/manuscript.tex) for the full methodology, split protocol, noise evaluation, and additional results.

> Originally built as a 3-member academic minor project; maintained and deployed independently here.

## License

Released under the [MIT License](LICENSE).
