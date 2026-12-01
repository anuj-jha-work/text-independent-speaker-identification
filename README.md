# Text-Independent Speaker Identification

A closed-set speaker identification system that compares a classical MFCC baseline with frozen WavLM speech representations. It includes a Streamlit demo, saved classifiers, dataset manifests, and evaluation artifacts for a 50-speaker VoxCeleb1 experiment.

[**Open the live demo**](https://speaker-identification-anuj.streamlit.app/) · [VoxCeleb1 dataset](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html) · [Hugging Face dataset mirror](https://huggingface.co/datasets/ProgramComputer/voxceleb)

## What it does

The app accepts a WAV recording, converts it to mono 16 kHz audio, extracts features, and ranks the recording against 50 enrolled VoxCeleb1 speakers. Choose either model in the sidebar:

| Model | Representation | Classifier |
|---|---|---|
| MFCC + SVM | 160 statistical features from 40 MFCCs, deltas, and delta-deltas | Standardized RBF SVM |
| WavLM + SVM | 768-dimensional mean-pooled hidden state from WavLM-Base-Plus layer 5 | Standardized RBF SVM |

Both trained classifiers are included in `results/`. The WavLM backbone is fetched from Hugging Face when needed; the first WavLM inference requires an internet connection and has a longer startup time.

## Evaluation

The experiment uses 6,323 recordings from 50 speakers, with 4,810 training and 1,513 held-out test recordings. Train and test partitions are video-disjoint. The figures below are from the checked-in evaluation artifacts.

| Model | Tuning CV accuracy | Held-out test accuracy | Held-out macro-F1 |
|---|---:|---:|---:|
| MFCC + SVM | 65.51% | 70.39% | 0.6371 |
| WavLM layer 5 + SVM | 94.42% | 97.42% | 0.9589 |

**Validation detail:** both final test scores use the same video-disjoint test partition. The WavLM tuning score uses three-fold `StratifiedGroupKFold` grouped by source video; the MFCC tuning score uses ordinary three-fold cross-validation and is not video-grouped. The tuning scores are therefore not directly comparable. See the [WavLM metrics](results/wavlm_svm/metrics.json), [MFCC metrics](results/mfcc_svm/metrics.json), and [noise robustness results](results/noise_robustness/summary_metrics.csv).

The repository also contains an exploratory noise stress test on a fixed 250-recording subset, mixing MUSAN speech, music, and noise at 0, 5, 10, and 20 dB SNR. These controlled results are not a substitute for testing in real deployment environments.

## Run the demo locally

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

Open the local URL printed by Streamlit. Upload a WAV file or choose a repository sample if one is available. The tracked repository does not include sample audio, so the upload option is available immediately. The app runs inference on CPU.

## Reproduce training

Audio and intermediate feature arrays are not included. To recreate the experiment, obtain VoxCeleb1 through its official access process and comply with the dataset's terms. Arrange the selected audio under `data/wav/` as described by the tracked manifests, then run the relevant pipeline from the repository root:

```bash
python scripts/verify_dataset.py
python scripts/extract_mfcc_features.py
python scripts/train_mfcc_svm.py
python scripts/extract_wavlm_layers.py
python scripts/train_wavlm_layers.py
python scripts/train_wavlm_svm.py
```

WavLM feature extraction downloads the pretrained `microsoft/wavlm-base-plus` model and can take substantial time and storage. Generated audio and feature files are ignored by Git. Dataset availability and acceptance of its terms are required independently of this repository.

## Repository map

```text
app.py                         Streamlit inference application
data/manifests/                Dataset and split manifests; no audio
scripts/                       Dataset, feature, training, and evaluation pipeline
results/mfcc_svm/              MFCC classifier and evaluation outputs
results/wavlm_svm/             WavLM classifier and evaluation outputs
results/wavlm_layers/          Layer-selection experiment outputs
results/noise_robustness/      MUSAN noise stress-test outputs
requirements.txt               Python dependencies
```

## Scope and limitations

- This is a closed-set classifier: it always ranks one of the 50 enrolled speakers. It does not detect unknown speakers or implement speaker verification.
- The displayed confidence ranks the enrolled classes; it is not an open-set verification score or evidence of identity.
- The benchmark covers a selected VoxCeleb1 subset. Performance on other speakers, microphones, languages, and recording conditions has not been established.
- Noise experiments use a fixed subset and synthetic mixtures; they do not establish field robustness.
- Treat voice recordings as sensitive data. This research demo is not validated for access control, employment decisions, forensics, or other consequential use.

## License and data

The code is provided under the repository's [MIT License](LICENSE). VoxCeleb1 and MUSAN are external datasets with their own access requirements and terms; they are not redistributed here.
