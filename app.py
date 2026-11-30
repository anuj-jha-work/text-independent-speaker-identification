import html
import io
import tempfile
import time
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
import torch
from transformers import AutoFeatureExtractor, AutoModel

st.set_page_config(
    page_title="VOXPRINT // Acoustic Biometric Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --studio-bg: #07090E;
        --studio-panel: #0E131F;
        --studio-line: rgba(255, 255, 255, 0.08);
        --studio-muted: #94A3B8;
        --studio-emerald: #00E5A0;
        --studio-amber: #F59E0B;
        --studio-blue: #38BDF8;
    }

    .stApp {
        background:
            radial-gradient(ellipse 52rem 25rem at 48% 0%, rgba(0, 229, 160, 0.075), transparent 68%),
            radial-gradient(ellipse 38rem 23rem at 95% 3%, rgba(56, 189, 248, 0.055), transparent 70%),
            var(--studio-bg);
        color: #F8FAFC;
        font-family: Inter, "Segoe UI", Arial, sans-serif;
    }

    [data-testid="stSidebar"] {
        background: #0A0D14;
        border-right: 1px solid var(--studio-line);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.4rem;
    }

    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    h1, h2, h3, p, label, span {
        text-wrap: pretty;
    }

    h2 {
        letter-spacing: -0.035em;
    }

    .mono,
    [data-testid="stMetricValue"],
    [data-testid="stMetricLabel"],
    code {
        font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace !important;
        font-variant-numeric: tabular-nums;
    }

    .masthead {
        position: relative;
        overflow: hidden;
        padding: 2rem 2rem 1.8rem;
        margin: 0 0 2rem;
        border: 1px solid var(--studio-line);
        border-radius: 6px;
        background: linear-gradient(110deg, rgba(14, 19, 31, 0.96), rgba(11, 17, 26, 0.78));
    }

    .masthead::before {
        position: absolute;
        inset: -2rem 12% auto;
        height: 13rem;
        content: "";
        pointer-events: none;
        background:
            radial-gradient(ellipse at 38% 0%, rgba(0, 229, 160, 0.15), transparent 55%),
            radial-gradient(ellipse at 78% 0%, rgba(56, 189, 248, 0.12), transparent 50%);
        filter: blur(20px);
    }

    .masthead-content {
        position: relative;
        z-index: 1;
    }

    .brand-line {
        margin: 0 0 1.1rem;
        color: #D7E2EE;
        font: 600 0.76rem/1.4 "SFMono-Regular", Consolas, monospace;
        letter-spacing: 0.16em;
    }

    .masthead-title {
        max-width: 54rem;
        margin: 0;
        color: #F8FAFC;
        font-size: clamp(2.1rem, 5vw, 4.25rem);
        font-weight: 650;
        letter-spacing: -0.065em;
        line-height: 0.98;
    }

    .masthead-tagline {
        max-width: 48rem;
        margin: 1.15rem 0 1.5rem;
        color: #A7B3C4;
        font-size: 1rem;
        line-height: 1.65;
    }

    .status-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.48rem;
        padding: 0.42rem 0.62rem;
        border: 1px solid var(--studio-line);
        border-radius: 3px;
        background: rgba(7, 9, 14, 0.42);
        color: #C6D0DD;
        font: 500 0.64rem/1.2 "SFMono-Regular", Consolas, monospace;
        letter-spacing: 0.055em;
    }

    .status-dot {
        color: var(--studio-emerald);
        font-size: 0.7rem;
    }

    .section-kicker {
        margin: 0 0 0.55rem;
        color: var(--studio-muted);
        font: 500 0.68rem/1.3 "SFMono-Regular", Consolas, monospace;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }

    .engine-card {
        padding: 1rem;
        margin: 0.75rem 0 1rem;
        border: 1px solid var(--studio-line);
        border-left: 3px solid var(--engine-accent);
        border-radius: 4px;
        background: linear-gradient(115deg, rgba(255, 255, 255, 0.035), rgba(255, 255, 255, 0.012));
    }

    .engine-name {
        margin: 0 0 0.45rem;
        color: #F8FAFC;
        font: 600 0.8rem/1.35 "SFMono-Regular", Consolas, monospace;
        letter-spacing: 0.035em;
    }

    .engine-tagline {
        margin: 0 0 0.85rem;
        color: #A7B3C4;
        font-size: 0.82rem;
        line-height: 1.5;
    }

    .spec-list {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
    }

    .spec-chip {
        padding: 0.32rem 0.45rem;
        border: 1px solid var(--studio-line);
        border-radius: 2px;
        color: #D1D9E4;
        font: 500 0.61rem/1.2 "SFMono-Regular", Consolas, monospace;
    }

    .engine-telemetry {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.45rem;
        margin-top: 0.75rem;
    }

    .engine-telemetry div {
        padding: 0.55rem 0.45rem;
        border: 1px solid var(--studio-line);
        background: rgba(7, 9, 14, 0.45);
    }

    .engine-telemetry small,
    .engine-telemetry strong {
        display: block;
        font-family: "SFMono-Regular", Consolas, monospace;
    }

    .engine-telemetry small {
        margin-bottom: 0.3rem;
        color: #8290A3;
        font-size: 0.55rem;
        letter-spacing: 0.08em;
    }

    .engine-telemetry strong {
        color: var(--engine-accent);
        font-size: 0.7rem;
    }

    div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
        border-color: var(--studio-line);
        border-radius: 4px;
        background: #0E131F;
    }

    div.stButton > button {
        min-height: 2.85rem;
        border: 1px solid var(--studio-emerald);
        border-radius: 3px;
        background: var(--studio-emerald);
        color: #06120F;
        font: 700 0.75rem/1.2 "SFMono-Regular", Consolas, monospace;
        letter-spacing: 0.09em;
        transition: transform 120ms ease, box-shadow 120ms ease, background 120ms ease;
    }

    div.stButton > button:hover {
        transform: translateY(-1px);
        background: #31F0B6;
        box-shadow: 0 7px 22px rgba(0, 229, 160, 0.18);
        color: #06120F;
    }

    div.stButton > button:active {
        transform: translateY(1px) scale(0.995);
        box-shadow: none;
    }

    div.stButton > button:focus-visible {
        outline: 2px solid #38BDF8;
        outline-offset: 3px;
    }

    [data-testid="stFileUploader"] section {
        border: 1px dashed rgba(255, 255, 255, 0.16);
        border-radius: 4px;
        background: rgba(14, 19, 31, 0.72);
        transition: border-color 140ms ease, background 140ms ease;
    }

    [data-testid="stFileUploader"] section:hover {
        border-color: rgba(0, 229, 160, 0.68);
        background: rgba(0, 229, 160, 0.045);
    }

    [data-testid="stFileUploader"] button {
        border: 1px solid var(--studio-line);
        border-radius: 3px;
        background: #151C29;
        color: #E2E8F0;
        transition: border-color 120ms ease, background 120ms ease;
    }

    [data-testid="stFileUploader"] button:hover {
        border-color: var(--studio-emerald);
        background: #1A2632;
        color: #F8FAFC;
    }

    .signal-bar {
        display: grid;
        grid-template-columns: minmax(10rem, 2fr) repeat(3, minmax(6rem, 1fr));
        gap: 0;
        margin: 0.85rem 0 0.75rem;
        border: 1px solid var(--studio-line);
        border-radius: 4px;
        background: #0E131F;
    }

    .signal-cell {
        min-width: 0;
        padding: 0.72rem 0.85rem;
        border-right: 1px solid var(--studio-line);
    }

    .signal-cell:last-child {
        border-right: 0;
    }

    .signal-label {
        display: block;
        margin-bottom: 0.32rem;
        color: #8290A3;
        font: 500 0.59rem/1.2 "SFMono-Regular", Consolas, monospace;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }

    .signal-value {
        display: block;
        overflow: hidden;
        color: #E2E8F0;
        font: 600 0.72rem/1.35 "SFMono-Regular", Consolas, monospace;
        text-overflow: ellipsis;
        white-space: nowrap;
    }

    .signal-locked {
        color: var(--studio-emerald);
    }

    .waveform-shell {
        overflow: hidden;
        padding: 0.5rem 0.7rem 0.25rem;
        border-radius: 4px 4px 0 0;
        background: #0E131F;
    }

    .waveform-shell svg {
        display: block;
        width: 100%;
        height: 8.5rem;
    }

    [data-testid="stAudio"] {
        margin-top: 0;
    }

    [data-testid="stMetric"] {
        padding: 0.85rem;
        border: 1px solid var(--studio-line);
        border-radius: 4px;
        background: rgba(14, 19, 31, 0.72);
    }

    [data-testid="stMetricValue"] {
        color: #F8FAFC;
        font-size: 1.45rem;
    }

    [data-testid="stMetricLabel"] {
        color: #94A3B8;
        font-size: 0.69rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }

    .verdict-card {
        padding: 1.25rem 1.4rem;
        margin: 0.4rem 0 1rem;
        border: 1px solid var(--studio-line);
        border-left: 4px solid var(--model-accent);
        border-radius: 4px;
        background:
            linear-gradient(100deg, color-mix(in srgb, var(--model-accent) 9%, transparent), transparent 54%),
            #0E131F;
        box-shadow: inset 12px 0 36px color-mix(in srgb, var(--model-accent) 5%, transparent);
    }

    .verdict-kicker {
        margin-bottom: 0.55rem;
        color: var(--model-accent);
        font: 600 0.65rem/1.3 "SFMono-Regular", Consolas, monospace;
        letter-spacing: 0.13em;
    }

    .verdict-name {
        margin: 0;
        color: #F8FAFC;
        font-size: 1.35rem;
        font-weight: 620;
        letter-spacing: -0.035em;
    }

    .verdict-id {
        margin-top: 0.35rem;
        color: #CBD5E1;
        font: 600 clamp(1.3rem, 3vw, 2rem)/1.2 "SFMono-Regular", Consolas, monospace;
        letter-spacing: 0.04em;
    }

    .verdict-foot {
        margin-top: 0.75rem;
        color: #8290A3;
        font: 500 0.62rem/1.4 "SFMono-Regular", Consolas, monospace;
        letter-spacing: 0.08em;
    }

    .candidate-deck {
        display: grid;
        gap: 0.7rem;
        padding: 0.95rem 1rem;
        border: 1px solid var(--studio-line);
        border-radius: 4px;
        background: #0E131F;
    }

    .candidate-labels {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        color: #CBD5E1;
        font: 500 0.7rem/1.3 "SFMono-Regular", Consolas, monospace;
    }

    .candidate-labels span:first-child {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }

    .candidate-track {
        height: 4px;
        margin-top: 0.35rem;
        overflow: hidden;
        border-radius: 2px;
        background: rgba(255, 255, 255, 0.08);
    }

    .candidate-fill {
        height: 100%;
        border-radius: inherit;
        background: var(--model-accent);
        box-shadow: 0 0 12px color-mix(in srgb, var(--model-accent) 45%, transparent);
    }

    .pipeline-stage {
        padding: 0.65rem 0.75rem;
        margin: 0.35rem 0;
        border: 1px solid var(--studio-line);
        border-left: 2px solid var(--studio-blue);
        border-radius: 3px;
        background: rgba(255, 255, 255, 0.025);
    }

    .pipeline-stage strong {
        color: #E2E8F0;
        font: 600 0.67rem/1.3 "SFMono-Regular", Consolas, monospace;
        letter-spacing: 0.06em;
    }

    .pipeline-stage p {
        margin: 0.28rem 0 0;
        color: #94A3B8;
        font-size: 0.75rem;
    }

    [data-testid="stExpander"] {
        border-color: var(--studio-line);
        border-radius: 4px;
        background: rgba(14, 19, 31, 0.48);
    }

    @media (max-width: 760px) {
        .masthead {
            padding: 1.4rem 1.1rem;
        }

        .signal-bar {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }

        .signal-cell:nth-child(2) {
            border-right: 0;
        }

        .signal-cell:nth-child(-n+2) {
            border-bottom: 1px solid var(--studio-line);
        }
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
WAVEFORM_BARS = 64
WAVEFORM_WINDOW_SECONDS = 12

MODEL_SPECS = {
    "MFCC + SVM": {
        "accent": "#F59E0B",
        "tagline": (
            "Ultra-low-latency cepstral baseline — deterministic spectral "
            "envelope extraction."
        ),
        "specs": (
            "Cepstral Coefficients",
            "Classical DSP",
            "Sub-10ms CPU Inference",
        ),
        "feature_dimensions": 160,
        "feature_label": "160-D",
    },
    "WavLM + SVM": {
        "accent": "#00E5A0",
        "tagline": (
            "Deep contextual speech transformer — built for noisy, "
            "real-world acoustics."
        ),
        "specs": (
            "768-D Embeddings",
            "Self-Supervised Transformer",
            "High Noise Resilience",
        ),
        "feature_dimensions": 768,
        "feature_label": "768-D",
    },
}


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


def load_audio(audio_path):
    audio, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    return audio


def extract_mfcc_from_audio(audio):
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

    return features.reshape(1, -1)


def extract_mfcc(audio_path):
    audio = load_audio(audio_path)
    return extract_mfcc_from_audio(audio), len(audio) / SAMPLE_RATE


def extract_wavlm_embedding_from_audio(audio):
    extractor = load_wavlm_extractor()
    model = load_wavlm_model()

    inputs = extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True)

    layer_5_hidden = outputs.hidden_states[5]
    embedding = layer_5_hidden.mean(dim=1).squeeze(0).cpu().numpy().astype(np.float32)

    return embedding.reshape(1, -1)


def extract_wavlm_embedding(audio_path):
    return extract_wavlm_embedding_from_audio(load_audio(audio_path))


@st.cache_data(show_spinner=False)
def waveform_amplitudes(audio_bytes):
    with sf.SoundFile(io.BytesIO(audio_bytes)) as audio_file:
        frame_count = min(
            audio_file.frames,
            audio_file.samplerate * WAVEFORM_WINDOW_SECONDS,
        )
        audio = audio_file.read(
            frames=frame_count,
            dtype="float32",
            always_2d=True,
        )

    if audio.size == 0:
        raise ValueError("The WAV file contains no audio samples.")

    mono = audio.mean(axis=1)
    edges = np.linspace(0, len(mono), WAVEFORM_BARS + 1, dtype=np.int64)
    amplitudes = np.array([
        float(np.max(np.abs(mono[start:end]))) if end > start else 0.0
        for start, end in zip(edges[:-1], edges[1:])
    ])
    peak = float(amplitudes.max())
    return amplitudes / peak if peak > 0 else amplitudes


def render_pipeline_stage(container, label, description):
    container.markdown(
        f"""
        <div class="pipeline-stage">
            <strong>{label}</strong>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_candidate_breakdown(probabilities, classes, metadata, accent):
    candidate_indices = np.argsort(probabilities)[::-1][:5]
    rows = []

    for index in candidate_indices:
        speaker_id = str(classes[index])
        speaker_name = metadata.get(speaker_id, {}).get("name", speaker_id)
        candidate = html.escape(f"{speaker_name} // {speaker_id}")
        probability = float(probabilities[index])
        percentage = max(0.0, min(probability * 100, 100.0))
        rows.append(
            f"""
            <div>
                <div class="candidate-labels">
                    <span>{candidate}</span>
                    <span>{percentage:.1f}%</span>
                </div>
                <div class="candidate-track">
                    <div class="candidate-fill" style="width: {percentage:.2f}%;"></div>
                </div>
            </div>
            """
        )

    st.markdown(
        f'<div class="candidate-deck" style="--model-accent: {accent};">'
        + "".join(rows)
        + "</div>",
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.markdown('<p class="section-kicker">01 // Engine Select</p>', unsafe_allow_html=True)
    selected_model = st.selectbox(
        "Inference engine",
        ["MFCC + SVM", "WavLM + SVM"],
        label_visibility="collapsed",
    )
    model_spec = MODEL_SPECS[selected_model]
    accent = model_spec["accent"]
    feature_dimensions = model_spec["feature_dimensions"]
    specs = "".join(
        f'<span class="spec-chip">{html.escape(spec)}</span>'
        for spec in model_spec["specs"]
    )

    st.markdown(
        f"""
        <div class="engine-card" style="--engine-accent: {accent};">
            <p class="engine-name">{html.escape(selected_model.upper())}</p>
            <p class="engine-tagline">{html.escape(model_spec["tagline"])}</p>
            <div class="spec-list">{specs}</div>
            <div class="engine-telemetry">
                <div><small>HOST</small><strong>CPU</strong></div>
                <div><small>PIPELINE</small><strong>16 kHz</strong></div>
                <div><small>VECTOR</small><strong>{feature_dimensions}-D</strong></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("MODEL TARGET // VOXCELEB1 · 50 ENROLLED SPEAKERS")

st.markdown(
    """
    <header class="masthead">
        <div class="masthead-content">
            <p class="brand-line">VOXPRINT // ACOUSTIC BIOMETRIC ENGINE</p>
            <h1 class="masthead-title">A voice is a signal.<br>Make it measurable.</h1>
            <p class="masthead-tagline">
                Zero-passphrase speaker verification powered by self-supervised
                speech representations.
            </p>
            <div class="status-pills">
                <span class="status-pill"><span class="status-dot">●</span>16kHz PCM PIPELINE</span>
                <span class="status-pill"><span class="status-dot">●</span>VOXCELEB1 BENCHMARKED</span>
                <span class="status-pill"><span class="status-dot">●</span>CLOSED-SET ENGINE</span>
            </div>
        </div>
    </header>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="section-kicker">02 // Signal Acquisition</p>', unsafe_allow_html=True)
audio_source = st.radio(
    "Input source",
    ["Upload WAV", "Repository sample"],
    horizontal=True,
    label_visibility="collapsed",
)

sample_files = sorted((ROOT / "data").rglob("*.wav"))
audio_bytes = None
audio_path = None
audio_name = None

if audio_source == "Upload WAV":
    uploaded_file = st.file_uploader(
        "Drop a WAV signal or browse files",
        type=["wav"],
        help="WAV audio is decoded, mixed to mono, and resampled to 16 kHz for inference.",
    )
    if uploaded_file is not None:
        audio_bytes = uploaded_file.getvalue()
        audio_name = uploaded_file.name
else:
    if sample_files:
        selected_sample = st.selectbox(
            "Repository sample",
            sample_files,
            format_func=lambda path: str(path.relative_to(ROOT)),
        )
        audio_path = selected_sample
        audio_name = str(selected_sample.relative_to(ROOT))
        audio_bytes = selected_sample.read_bytes()
    else:
        st.info("No WAV samples are present under data/.")

if audio_bytes is not None:
    try:
        signal_info = sf.info(io.BytesIO(audio_bytes))
        duration_seconds = signal_info.frames / signal_info.samplerate
        amplitudes = waveform_amplitudes(audio_bytes)

        escaped_name = html.escape(audio_name or "Unknown source")
        sample_rate_label = f"{signal_info.samplerate:,} Hz"
        channel_label = f"{signal_info.channels} CH"
        bar_color = accent
        waveform_rects = []
        svg_height = 136
        for index, amplitude in enumerate(amplitudes):
            height = max(3.0, float(amplitude) * 112)
            y = (svg_height - height) / 2
            x = 10 + index * 18
            waveform_rects.append(
                f'<rect x="{x}" y="{y:.1f}" width="8" height="{height:.1f}" '
                f'rx="1.5" fill="{bar_color}" opacity="0.88"/>'
            )
        waveform_svg = (
            '<div class="waveform-shell">'
            '<svg viewBox="0 0 1200 136" preserveAspectRatio="none" '
            'role="img" aria-label="Audio waveform preview">'
            '<line x1="0" y1="68" x2="1200" y2="68" '
            'stroke="#94A3B8" stroke-opacity="0.12" stroke-width="1"/>'
            + "".join(waveform_rects)
            + "</svg></div>"
        )

        st.markdown(
            f"""
            <div class="signal-bar">
                <div class="signal-cell">
                    <span class="signal-label">Source</span>
                    <span class="signal-value" title="{escaped_name}">{escaped_name}</span>
                </div>
                <div class="signal-cell">
                    <span class="signal-label">Duration</span>
                    <span class="signal-value">{duration_seconds:.3f} s</span>
                </div>
                <div class="signal-cell">
                    <span class="signal-label">Sample Rate / Channels</span>
                    <span class="signal-value">{sample_rate_label} / {channel_label}</span>
                </div>
                <div class="signal-cell">
                    <span class="signal-label">Signal Status</span>
                    <span class="signal-value signal-locked">● SIGNAL LOCKED</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(waveform_svg, unsafe_allow_html=True)
        st.audio(audio_bytes, format="audio/wav")
    except Exception as exc:
        st.error(f"Could not inspect this WAV signal: {exc}")

    if audio_bytes is not None and st.button(
        "EXECUTE VOICEPRINT MATCH",
        type="primary",
        use_container_width=True,
    ):
        start_time = time.perf_counter()
        temporary_path = None
        execution_status = None
        try:
            with st.status("PIPELINE ACTIVE // PROCESSING SIGNAL", expanded=True) as status:
                execution_status = status

                if audio_path is None:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_wav:
                        temp_wav.write(audio_bytes)
                        temporary_path = Path(temp_wav.name)
                    audio_path = temporary_path

                render_pipeline_stage(
                    status,
                    "STAGE 01 // SIGNAL CONDITIONING",
                    "Normalizing amplitude & resampling stream to 16,000 Hz mono...",
                )
                audio = load_audio(audio_path)

                render_pipeline_stage(
                    status,
                    "STAGE 02 // REPRESENTATION EXTRACTION",
                    "Projecting acoustic frames into speaker embedding space...",
                )
                if selected_model == "MFCC + SVM":
                    features = extract_mfcc_from_audio(audio)
                else:
                    features = extract_wavlm_embedding_from_audio(audio)

                render_pipeline_stage(
                    status,
                    "STAGE 03 // HYPERPLANE CLASSIFICATION",
                    "Evaluating SVM decision boundaries across enrolled identities...",
                )
                if selected_model == "MFCC + SVM":
                    classifier = load_mfcc_model()
                else:
                    classifier = load_wavlm_classifier()

                probabilities = classifier.predict_proba(features)[0]
                predicted_index = int(np.argmax(probabilities))
                predicted_speaker = str(classifier.classes_[predicted_index])
                confidence = float(probabilities[predicted_index])
                runner_up = (
                    float(np.partition(probabilities, -2)[-2])
                    if probabilities.size > 1
                    else 0.0
                )
                margin = confidence - runner_up
                latency_ms = (time.perf_counter() - start_time) * 1000
                status.update(
                    label="INFERENCE COMPLETE // MATCH SCORED",
                    state="complete",
                    expanded=True,
                )

            metadata = load_speaker_metadata()
            speaker_name = metadata.get(predicted_speaker, {}).get("name", predicted_speaker)
            safe_speaker_name = html.escape(speaker_name)
            safe_speaker_id = html.escape(predicted_speaker)

            st.markdown('<p class="section-kicker">03 // Biometric Verdict</p>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="verdict-card" style="--model-accent: {accent};">
                    <div class="verdict-kicker">BIOMETRIC MATCH DOSSIER // {html.escape(selected_model.upper())}</div>
                    <p class="verdict-name">{safe_speaker_name}</p>
                    <div class="verdict-id">{safe_speaker_id}</div>
                    <div class="verdict-foot">
                        CONFIDENCE {confidence:.1%}
                        &nbsp; // &nbsp; MARGIN {margin:.1%}
                        &nbsp; // &nbsp; EXECUTION {latency_ms:.2f} ms
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            confidence_col, margin_col, latency_col = st.columns(3)
            confidence_col.metric("Winning confidence", f"{confidence:.1%}")
            margin_col.metric("Margin to runner-up", f"{margin:.1%}")
            latency_col.metric("Execution latency", f"{latency_ms:.2f} ms")

            st.markdown("#### Top Candidate Speakers // Confidence Breakdown")
            render_candidate_breakdown(
                probabilities,
                classifier.classes_,
                metadata,
                accent,
            )

            with st.expander("Why This Architecture?"):
                if selected_model == "MFCC + SVM":
                    st.write(
                        "MFCC summarizes a signal with 160 cepstral and temporal "
                        "statistics. It has a small CPU footprint and is the fast "
                        "baseline; on the video-disjoint VoxCeleb1 test set it scored "
                        "70.39% accuracy. It uses local acoustic summaries and can "
                        "lose speaker cues under channel and noise variation."
                    )
                else:
                    st.write(
                        "WavLM Layer 5 produces a 768-dimensional contextual "
                        "representation before SVM classification. It scored 97.42% "
                        "accuracy on the same video-disjoint VoxCeleb1 test set, "
                        "with a longer model cold start and higher CPU cost."
                    )
                st.caption(
                    "Both models are closed-set classifiers over 50 enrolled speakers. "
                    "Confidence ranks those classes; it is not an open-set verification score."
                )
        except Exception as exc:
            if execution_status is not None:
                execution_status.update(
                    label="INFERENCE FAILED // PIPELINE HALTED",
                    state="error",
                    expanded=True,
                )
            st.error(f"Inference failed: {exc}")
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
