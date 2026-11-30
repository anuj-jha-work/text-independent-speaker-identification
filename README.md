https://speaker-identification-anuj.streamlit.app/

# Text-Independent Speaker Identification System

A Streamlit application that identifies a speaker from a speech recording without requiring a fixed spoken phrase. It compares a classical MFCC-based classifier with embeddings from the fifth hidden layer of Microsoft's WavLM Base Plus model. The project includes experiments using a 50-speaker, video-disjoint VoxCeleb1 subset and noise-robustness evaluations.

## Tech Stack

- Python
- Streamlit
- PyTorch and Hugging Face Transformers (WavLM)
- Librosa, NumPy, and pandas
- scikit-learn and joblib

## Key Features

- Upload and listen to WAV speech samples.
- Compare MFCC + SVM and WavLM Layer 5 + SVM predictions, confidence scores, and top candidates.
- Review speaker metadata and benchmark summaries.
- Explore training, layer-probing, and noise-evaluation scripts in `scripts/`.

The reported clean test-set accuracy is 70.39% for the MFCC baseline and 97.42% for WavLM Layer 5. See the included research manuscripts and result files for evaluation details.

## Local Setup

The app expects the trained classifiers in `results/mfcc_svm/` and `results/wavlm_svm/`. The WavLM feature extractor and base model are downloaded from Hugging Face when first needed.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

The app opens at `http://localhost:8501`. Upload a WAV recording to compare the two speaker predictions.

## Deployment

**Recommended: Streamlit Community Cloud.** It is the most direct fit because the project is already a Streamlit app.

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create an app from the repository, select the `main` branch, and set the app file to `app.py`.
3. Streamlit installs Python dependencies from `requirements.txt` and system packages from `packages.txt`; no separate build command is needed. The app launch command is `streamlit run app.py` (Community Cloud runs it automatically).

Initial dependency installation and the first WavLM model download can take longer than five minutes; deployment setup itself is minimal. The app uses CPU inference, so prediction latency depends on the hosting resources and audio length.

## Repository Contents

- `app.py` — Streamlit inference and results interface
- `scripts/` — dataset preparation, feature extraction, training, and evaluation scripts
- `data/manifests/` — dataset manifests and speaker metadata
- `results/` and `reports/` — trained classifiers and experiment outputs
- `RESEARCH_PAPER_MANUSCRIPT.md` and `paper/manuscript.tex` — research write-ups

## Collaboration

Originally built as a 3-member academic minor project; maintained and deployed independently here.

## License

See [LICENSE](LICENSE).
