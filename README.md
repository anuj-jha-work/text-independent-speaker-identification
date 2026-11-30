[Live demo](https://speaker-identification-anuj.streamlit.app/) · [VoxCeleb1 dataset portal](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html) · [Hugging Face dataset mirror](https://huggingface.co/datasets/ProgramComputer/voxceleb)

## Overview

This system performs closed-set, text-independent speaker identification on VoxCeleb1. It compares 160-dimensional MFCC features with pre-trained WavLM-Base-Plus representations, using an SVM classifier for each feature set. The evaluation uses a 50-speaker, video-disjoint split.

## Live Demo & Dataset

The [Streamlit demo](https://speaker-identification-anuj.streamlit.app/) accepts WAV files for inference. The [Oxford VoxCeleb1 portal](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html) provides dataset details and access information; the [Hugging Face mirror](https://huggingface.co/datasets/ProgramComputer/voxceleb) requires sign-in and acceptance of its dataset conditions. No sample WAV audio is included in `data/`; it contains manifests and metadata.

## Benchmarks

Held-out test results from the saved model metrics and the project manuscript:

| Model | Features | CV accuracy | Test accuracy | Test macro-F1 |
|---|---|---:|---:|---:|
| MFCC + SVM | 160-D MFCC, delta, and delta-delta statistics | 65.51% | 70.39% | 0.6371 |
| WavLM + SVM | 768-D Layer 5 mean-pooled representation | 94.42% | 97.42% | 0.9589 |

The test set contains 1,513 recordings from 50 speakers. This is a closed-set identification evaluation; it does not report open-set verification metrics such as EER.

## Pipeline

`16 kHz WAV -> Preprocessing -> Feature Extraction (MFCC / WavLM) -> SVM -> Speaker ID`

## Local Setup

```powershell
git clone https://github.com/anuj-jha-work/text-independent-speaker-identification.git
cd text-independent-speaker-identification
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Trade-offs & Limitations

- MFCC inference is faster on CPU. WavLM has a longer cold start because its pre-trained model must be loaded, and CPU inference takes longer.
- The classifier only predicts among its 50 enrolled speakers. Adding speakers requires training and evaluating a new classifier.
- The app accepts WAV input and resamples it to mono 16 kHz. Repository sample WAV files are not included.

## Context

This began as a three-member minor project and is maintained and deployed independently here.
