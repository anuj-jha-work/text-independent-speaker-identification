
import tempfile
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoFeatureExtractor, AutoModel

# --------------------------------------------------
# Page & Aesthetics Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="AuraVoice — Enterprise Speaker Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Premium Custom CSS (Glassmorphism, Vibrant Accents, Modern Typography)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Gradient header badge */
    .hero-badge {
        display: inline-block;
        padding: 4px 14px;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.15), rgba(168, 85, 247, 0.15));
        border: 1px solid rgba(139, 92, 246, 0.35);
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        color: #8b5cf6;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }

    .hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1e293b 0%, #4338ca 50%, #7c3aed 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        line-height: 1.2;
    }

    .hero-subtitle {
        font-size: 1.05rem;
        color: #64748b;
        margin-bottom: 1.8rem;
    }

    /* Glass Cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.7);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(226, 232, 240, 0.8);
        border-radius: 16px;
        padding: 1.4rem;
        box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 25px -5px rgba(99, 102, 241, 0.1);
    }

    .model-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.8rem;
    }

    .model-pill-mfcc {
        background: #f1f5f9;
        color: #475569;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 6px;
        border: 1px solid #cbd5e1;
    }

    .model-pill-wavlm {
        background: #f5f3ff;
        color: #7c3aed;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 6px;
        border: 1px solid #ddd6fe;
    }

    .speaker-name {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.2rem;
    }

    .speaker-sub {
        font-size: 0.85rem;
        color: #64748b;
        margin-bottom: 1rem;
    }

    .confidence-meter {
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }

    /* Match Pill */
    .status-banner-match {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.1), rgba(5, 150, 105, 0.15));
        border: 1px solid rgba(16, 185, 129, 0.4);
        border-radius: 12px;
        padding: 1rem 1.4rem;
        color: #065f46;
        font-weight: 600;
        margin-top: 1.2rem;
    }

    .status-banner-diff {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.1), rgba(217, 119, 6, 0.15));
        border: 1px solid rgba(245, 158, 11, 0.4);
        border-radius: 12px;
        padding: 1rem 1.4rem;
        color: #92400e;
        font-weight: 600;
        margin-top: 1.2rem;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Project Configuration
# --------------------------------------------------
ROOT = Path(__file__).resolve().parent

MFCC_MODEL_PATH = ROOT / "results" / "mfcc_svm" / "mfcc_svm_model.joblib"
WAVLM_MODEL_PATH = ROOT / "results" / "wavlm_svm" / "wavlm_svm_model.joblib"
METADATA_PATH = ROOT / "data" / "manifests" / "vox1_meta.csv"

WAVLM_MODEL_NAME = "microsoft/wavlm-base-plus"
DEVICE = torch.device("cpu")
SAMPLE_RATE = 16000

# --------------------------------------------------
# Cached Model & Metadata Loaders
# --------------------------------------------------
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


# --------------------------------------------------
# Preprocessing Routines (160-dim MFCC & Layer 5 WavLM)
# --------------------------------------------------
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

    # Layer 5 (Index 5) contains the optimal speaker representations
    layer_5_hidden = outputs.hidden_states[5]
    embedding = layer_5_hidden.mean(dim=1).squeeze(0).cpu().numpy().astype(np.float32)

    return embedding.reshape(1, -1)


# --------------------------------------------------
# Sidebar: System Specifications & Enrolled Speakers
# --------------------------------------------------
with st.sidebar:
    st.markdown("### 🎙️ **AuraVoice System**")
    st.markdown("**Closed-Set Speaker Recognition Platform**")
    st.markdown("---")

    st.markdown("#### **Benchmark Metrics (Test Set)**")
    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        st.metric("MFCC Acc", "70.4%", delta="+3.8%")
        st.caption("160-dim dynamics")
    with col_sb2:
        st.metric("WavLM Acc", "97.4%", delta="+15.2%")
        st.caption("Layer 5 embedding")

    st.markdown("---")
    st.markdown("#### **Enrolled Corpus**")
    st.markdown("- **Speakers:** 50 distinct celebrities")
    st.markdown("- **Dataset:** VoxCeleb1 (Video-disjoint split)")
    st.markdown("- **Sampling Rate:** 16,000 Hz Mono")
    st.markdown("- **Audio Formats:** WAV 16-bit PCM")

    metadata = load_speaker_metadata()
    with st.expander("🔍 View Enrolled Speaker Directory"):
        search_query = st.text_input("Filter speaker name...", "")
        speakers_list = [
            f"**{spk_id}**: {info['name']} ({info['nationality']})"
            for spk_id, info in metadata.items()
            if search_query.lower() in info["name"].lower() or search_query.lower() in spk_id.lower()
        ]
        st.markdown("\n".join(speakers_list[:25]))
        if len(speakers_list) > 25:
            st.caption(f"...and {len(speakers_list) - 25} more")


# --------------------------------------------------
# Main UI Layout
# --------------------------------------------------
st.markdown('<span class="hero-badge">Biometric Lab</span>', unsafe_allow_html=True)
st.markdown('<h1 class="hero-title">Speaker Identification & Comparative Analysis</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-subtitle">Evaluate and compare traditional acoustic frequency representations against self-supervised transformer representations in real-time.</p>',
    unsafe_allow_html=True
)

# Upload Area
upload_col, info_col = st.columns([1.6, 1])

with upload_col:
    uploaded_file = st.file_uploader(
        "Upload a speech sample (WAV audio)",
        type=["wav"],
        help="Upload a speech recording from the VoxCeleb dataset or test recordings."
    )

with info_col:
    st.markdown("#### 💡 Quick Test Guide")
    st.markdown("""
    1. Upload any `.wav` audio clip from `data/wav/`
    2. Review the audio waveform and playback
    3. Click **Analyze Speaker Identity** to generate parallel predictions and confidence probabilities.
    """)

if uploaded_file is not None:
    st.markdown("---")
    audio_bytes = uploaded_file.getvalue()

    col_audio, col_meta = st.columns([2, 1])
    with col_audio:
        st.audio(audio_bytes, format="audio/wav")
    with col_meta:
        file_size_kb = len(audio_bytes) / 1024
        st.caption(f"📁 **File:** {uploaded_file.name} ({file_size_kb:.1f} KB)")

    if st.button("🚀 Analyze Speaker Identity", type="primary", use_container_width=True):
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_wav:
                temp_wav.write(audio_bytes)
                temporary_path = Path(temp_wav.name)

            with st.spinner("Extracting multi-resolution acoustic representations & inferring..."):
                # Load models
                mfcc_clf = load_mfcc_model()
                wavlm_clf = load_wavlm_classifier()

                # Feature extraction
                mfcc_feats, duration_sec = extract_mfcc(temporary_path)
                wavlm_feats = extract_wavlm_embedding(temporary_path)

                # Probabilities & Predictions
                mfcc_probs = mfcc_clf.predict_proba(mfcc_feats)[0]
                mfcc_conf = float(mfcc_probs.max())
                mfcc_pred = str(mfcc_clf.classes_[mfcc_probs.argmax()])

                # Top-3 MFCC
                top3_mfcc_idx = np.argsort(mfcc_probs)[::-1][:3]
                top3_mfcc = [(str(mfcc_clf.classes_[i]), float(mfcc_probs[i])) for i in top3_mfcc_idx]

                wavlm_probs = wavlm_clf.predict_proba(wavlm_feats)[0]
                wavlm_conf = float(wavlm_probs.max())
                wavlm_pred = str(wavlm_clf.classes_[wavlm_probs.argmax()])

                # Top-3 WavLM
                top3_wavlm_idx = np.argsort(wavlm_probs)[::-1][:3]
                top3_wavlm = [(str(wavlm_clf.classes_[i]), float(wavlm_probs[i])) for i in top3_wavlm_idx]

            metadata = load_speaker_metadata()

            st.markdown("### 📊 Dual-Model Inference Analysis")
            col_m1, col_m2 = st.columns(2)

            # --- MFCC Card ---
            with col_m1:
                meta_mfcc = metadata.get(mfcc_pred, {"name": mfcc_pred, "gender": "N/A", "nationality": "N/A"})
                st.markdown(f"""
                <div class="metric-card">
                    <div class="model-header">
                        <span style="font-weight:700; color:#334155;">Classical Baseline</span>
                        <span class="model-pill-mfcc">MFCC + SVM</span>
                    </div>
                    <div class="speaker-name">{meta_mfcc['name']}</div>
                    <div class="speaker-sub">ID: <code>{mfcc_pred}</code> • {meta_mfcc['nationality']} • {meta_mfcc['gender']}</div>
                    <div style="margin-top:0.8rem; margin-bottom:0.2rem; color:#64748b; font-size:0.8rem; font-weight:600;">CONFIDENCE SCORE</div>
                    <div class="confidence-meter" style="color:#2563eb;">{mfcc_conf * 100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

                st.progress(mfcc_conf)

                with st.expander("Top Candidate Probabilities"):
                    for spk_id, prob in top3_mfcc:
                        name = metadata.get(spk_id, {}).get("name", spk_id)
                        st.write(f"**{name}** (`{spk_id}`): `{prob*100:.1f}%`")

            # --- WavLM Card ---
            with col_m2:
                meta_wavlm = metadata.get(wavlm_pred, {"name": wavlm_pred, "gender": "N/A", "nationality": "N/A"})
                st.markdown(f"""
                <div class="metric-card">
                    <div class="model-header">
                        <span style="font-weight:700; color:#4c1d95;">Deep Foundation Model</span>
                        <span class="model-pill-wavlm">WavLM Layer 5 + SVM</span>
                    </div>
                    <div class="speaker-name">{meta_wavlm['name']}</div>
                    <div class="speaker-sub">ID: <code>{wavlm_pred}</code> • {meta_wavlm['nationality']} • {meta_wavlm['gender']}</div>
                    <div style="margin-top:0.8rem; margin-bottom:0.2rem; color:#64748b; font-size:0.8rem; font-weight:600;">CONFIDENCE SCORE</div>
                    <div class="confidence-meter" style="color:#7c3aed;">{wavlm_conf * 100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

                st.progress(wavlm_conf)

                with st.expander("Top Candidate Probabilities"):
                    for spk_id, prob in top3_wavlm:
                        name = metadata.get(spk_id, {}).get("name", spk_id)
                        st.write(f"**{name}** (`{spk_id}`): `{prob*100:.1f}%`")

            # Consensus assessment
            if mfcc_pred == wavlm_pred:
                st.markdown(f"""
                <div class="status-banner-match">
                    ✅ <b>High Consensus Verdict:</b> Both independent models converged on <b>{meta_wavlm['name']}</b> ({wavlm_pred}).
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="status-banner-diff">
                    ⚠️ <b>Model Divergence Detected:</b> Classical MFCC predicted <b>{meta_mfcc['name']}</b>, whereas Deep WavLM Layer 5 predicted <b>{meta_wavlm['name']}</b>. WavLM exhibits 97.4% test accuracy and is the authoritative biometric signal.
                </div>
                """, unsafe_allow_html=True)

        except Exception as exc:
            st.error(f"Inference pipeline encountered an issue: {exc}")
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
