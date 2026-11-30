import tempfile
import time
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoFeatureExtractor, AutoModel

st.set_page_config(
    page_title="Speaker Identification — Inference Console",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        border: 1px solid #E2E8F0;
        border-radius: 4px;
        padding: 0.75rem;
    }
    [data-testid="stMetricValue"] {
        font-family: monospace;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ROOT = Path(__file__).resolve().parent

MFCC_MODEL_PATH = ROOT / "results" / "mfcc_svm" / "mfcc_svm_model.joblib"
WAVLM_MODEL_PATH = ROOT / "results" / "wavlm_svm" / "wavlm_svm_model.joblib"
METADATA_PATH = ROOT / "data" / "manifests" / "vox1_meta.csv"

WAVLM_MODEL_NAME = "microsoft/wavlm-base-plus"
DEVICE = torch.device("cpu")
SAMPLE_RATE = 16000


@st.cache_resource(show_spinner=False)
def load_mfcc_model():
    return joblib.load(MFCC_MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_wavlm_classifier():
    return joblib.load(WAVLM_MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_wavlm_extractor():
    return AutoFeatureExtractor.from_pretrained(WAVLM_MODEL_NAME)


@st.cache_resource(show_spinner=False)
def load_wavlm_model():
    model = AutoModel.from_pretrained(WAVLM_MODEL_NAME)
    model.to(DEVICE)
    model.eval()
    return model


@st.cache_data(show_spinner=False)
def load_speaker_metadata():
    if not METADATA_PATH.exists():
        return {}
    try:
        df = pd.read_csv(METADATA_PATH, sep="\t")
        meta = {}
        for _, row in df.iterrows():
            spk_id = str(row["VoxCeleb1 ID"]).strip()
            raw_name = str(row.get("VGGFace1 ID", spk_id)).replace("_", " ")
            gender = str(row.get("Gender", "Unknown")).upper()
            nationality = str(row.get("Nationality", "Unknown"))
            meta[spk_id] = {
                "name": raw_name,
                "gender": "Male" if gender == "M" else ("Female" if gender == "F" else gender),
                "nationality": nationality,
            }
        return meta
    except Exception:
        return {}


def extract_mfcc(audio_path):
    audio, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=40,
        n_fft=400,
        hop_length=160,
        n_mels=80,
    )
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(mfcc_delta, axis=1),
        np.mean(mfcc_delta2, axis=1),
    ]).astype(np.float32)

    return features.reshape(1, -1), len(audio) / SAMPLE_RATE


def extract_wavlm_embedding(audio_path):
    audio, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    extractor = load_wavlm_extractor()
    model = load_wavlm_model()

    inputs = extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True)

    layer_5_hidden = outputs.hidden_states[5]
    embedding = layer_5_hidden.mean(dim=1).squeeze(0).cpu().numpy().astype(np.float32)

    return embedding.reshape(1, -1)


with st.sidebar:
    st.subheader("Inference controls")
    selected_model = st.selectbox(
        "Model",
        ["MFCC + SVM", "WavLM-Base-Plus + SVM"],
    )
    feature_dimensions = 160 if selected_model == "MFCC + SVM" else 768
    st.caption(f"Feature dimensions: {feature_dimensions}")
    st.caption(f"Sample rate: {SAMPLE_RATE // 1000} kHz mono")

st.title("Speaker Identification — Inference Console")
st.caption("Closed-set, text-independent speaker identification on VoxCeleb1.")

st.header("Audio Input")
audio_source = st.radio(
    "Input source",
    ["Upload WAV", "Repository sample"],
    horizontal=True,
)
sample_files = sorted((ROOT / "data").rglob("*.wav"))
audio_bytes = None
audio_path = None
temporary_path = None
audio_name = None

if audio_source == "Upload WAV":
    uploaded_file = st.file_uploader("Select a WAV file", type=["wav"])
    if uploaded_file is not None:
        audio_bytes = uploaded_file.getvalue()
        audio_name = uploaded_file.name
else:
    if sample_files:
        selected_sample = st.selectbox(
            "Sample audio",
            sample_files,
            format_func=lambda path: str(path.relative_to(ROOT)),
        )
        audio_path = selected_sample
        audio_name = str(selected_sample.relative_to(ROOT))
        audio_bytes = selected_sample.read_bytes()
    else:
        st.info("No WAV samples are present under data/.")

if audio_bytes is not None:
    st.header("Audio Playback")
    st.audio(audio_bytes, format="audio/wav")
    st.caption(f"Input: {audio_name}")

    if st.button("Run inference", type="primary"):
        start_time = time.perf_counter()
        try:
            if audio_path is None:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_wav:
                    temp_wav.write(audio_bytes)
                    temporary_path = Path(temp_wav.name)
                audio_path = temporary_path

            if selected_model == "MFCC + SVM":
                classifier = load_mfcc_model()
                features, _ = extract_mfcc(audio_path)
            else:
                classifier = load_wavlm_classifier()
                features = extract_wavlm_embedding(audio_path)

            probabilities = classifier.predict_proba(features)[0]
            predicted_index = int(np.argmax(probabilities))
            predicted_speaker = str(classifier.classes_[predicted_index])
            confidence = float(probabilities[predicted_index])
            latency_ms = (time.perf_counter() - start_time) * 1000

            metadata = load_speaker_metadata()
            speaker_name = metadata.get(predicted_speaker, {}).get("name", predicted_speaker)

            st.header("Structured Results")
            result_col, confidence_col, latency_col = st.columns(3)
            result_col.metric("Predicted speaker", f"{speaker_name} ({predicted_speaker})")
            confidence_col.metric("Confidence", f"{confidence:.1%}")
            latency_col.metric("Inference latency", f"{latency_ms:.1f} ms")
            st.caption(f"Model: {selected_model}")
        except Exception as exc:
            st.error(f"Inference failed: {exc}")
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
