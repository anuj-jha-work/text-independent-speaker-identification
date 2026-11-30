
from pathlib import Path
from typing import Any, cast
import argparse
import hashlib
import json
import time

import joblib
import librosa
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoFeatureExtractor, AutoModel

ZERO_DIVISION: Any = 0


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

TEST_MANIFEST = ROOT / "data/manifests/voxceleb50_test_250.csv"
NOISE_MANIFEST = ROOT / "data/manifests/musan_selected_manifest.csv"

MFCC_MODEL_PATH = ROOT / "results/mfcc_svm/mfcc_svm_model.joblib"
WAVLM_MODEL_PATH = ROOT / "results/wavlm_svm/wavlm_svm_model.joblib"

WAVLM_NAME = "microsoft/wavlm-base-plus"
SAMPLE_RATE = 16000
SNR_LEVELS = [20, 10, 5, 0]
NOISE_TYPES = ["speech", "music", "noise"]

OUTPUT_DIR = ROOT / "results/noise_robustness"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

DEVICE = torch.device("cpu")


# --------------------------------------------------
# Audio helpers
# --------------------------------------------------

def resolve_path(value):
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def load_audio(path):
    audio, _ = librosa.load(
        str(path),
        sr=SAMPLE_RATE,
        mono=True
    )

    if audio.size == 0:
        raise ValueError(f"Empty audio file: {path}")

    if not np.isfinite(audio).all():
        raise ValueError(f"Invalid audio values: {path}")

    return audio.astype(np.float32)


def extract_mfcc_from_audio(audio):
    """Must match scripts/extract_mfcc_features.py (160-dim)."""

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=40,
        n_fft=400,
        hop_length=160,
        n_mels=80
    )

    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    # 40 mean + 40 std + 40 delta-mean + 40 delta2-mean = 160 features
    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(mfcc_delta, axis=1),
        np.mean(mfcc_delta2, axis=1),
    ]).astype(np.float32)

    if features.shape != (160,):
        raise ValueError(f"Expected 160 MFCC features, got {features.shape}")

    if not np.isfinite(features).all():
        raise ValueError("MFCC features contain NaN or infinity")

    return features


def prepare_noise(noise, target_length, rng):
    """Repeat a noise clip if needed, then take a random segment."""

    if noise.size == 0:
        raise ValueError("Noise clip is empty")

    if len(noise) < target_length:
        repeats = int(np.ceil(target_length / len(noise)))
        noise = np.tile(noise, repeats)

    max_start = len(noise) - target_length
    start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0

    return noise[start:start + target_length].astype(np.float32), start


def mix_at_snr(clean, noise, snr_db):
    """Mix noise to the requested approximate signal-to-noise ratio."""

    clean_power = float(np.mean(clean.astype(np.float64) ** 2))
    noise_power = float(np.mean(noise.astype(np.float64) ** 2))

    if clean_power <= 1e-12:
        raise ValueError("Clean audio has near-zero power")

    if noise_power <= 1e-12:
        raise ValueError("Noise clip has near-zero power")

    target_noise_power = clean_power / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(target_noise_power / noise_power)

    # Do not clip or peak-normalize: either would alter the intended SNR.
    return (clean + noise * scale).astype(np.float32)


def extract_wavlm_embedding(audio, extractor, model):
    """Must match scripts/train_wavlm_svm.py (Layer 5 mean pooling)."""
    inputs = extractor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt"
    )

    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True)
        # Layer 5 representations
        layer_5_hidden = outputs.hidden_states[5]
        embedding = layer_5_hidden.mean(dim=1)

    vector = embedding.squeeze(0).cpu().numpy().astype(np.float32)

    if vector.shape != (768,):
        raise ValueError(f"Expected 768 WavLM features, got {vector.shape}")

    if not np.isfinite(vector).all():
        raise ValueError("WavLM embedding contains NaN or infinity")

    return vector


def stable_seed(text):
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little")


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MFCC+SVM and frozen WavLM+SVM with noise."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of test recordings for a smoke test; 0 means all."
    )
    parser.add_argument(
        "--snrs",
        type=int,
        nargs="+",
        default=SNR_LEVELS,
        help="SNR levels, e.g. --snrs 20 10"
    )
    parser.add_argument(
        "--noise-types",
        nargs="+",
        choices=NOISE_TYPES,
        default=NOISE_TYPES
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the per-condition checkpoint CSV."
    )
    args = parser.parse_args()

    if args.limit < 0:
        raise ValueError("--limit must be 0 or a positive integer")

    if not args.snrs or any(snr not in SNR_LEVELS for snr in args.snrs):
        raise ValueError(f"Choose SNRs from {SNR_LEVELS}")

    for required in [
        TEST_MANIFEST,
        NOISE_MANIFEST,
        MFCC_MODEL_PATH,
        WAVLM_MODEL_PATH
    ]:
        if not required.is_file():
            raise FileNotFoundError(f"Required file not found: {required}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(TEST_MANIFEST)
    manifest = manifest.loc[manifest["split"] == "test"].copy()

    required_columns = {"audio_path", "speaker_id", "split"}
    if not required_columns.issubset(manifest.columns):
        raise ValueError(f"Manifest must contain {required_columns}")

    if args.limit:
        manifest = (
            manifest.groupby("speaker_id", group_keys=False)
            .head(1)
            .head(args.limit)
            .copy()
        )

    noise_manifest = pd.read_csv(NOISE_MANIFEST)
    noise_manifest = noise_manifest[
        noise_manifest["category"].isin(args.noise_types)
    ].copy()

    for category in args.noise_types:
        available = noise_manifest[noise_manifest["category"] == category]
        if len(available) == 0:
            raise ValueError(f"No MUSAN clips found for category: {category}")

        missing = [
            path for path in available["local_path"]
            if not resolve_path(path).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} missing clips for {category}; first: {missing[0]}"
            )

    print("Loading trained classifiers...")
    mfcc_classifier = joblib.load(MFCC_MODEL_PATH)
    wavlm_classifier = joblib.load(WAVLM_MODEL_PATH)

    print(f"Loading {WAVLM_NAME} on CPU...")
    extractor = AutoFeatureExtractor.from_pretrained(WAVLM_NAME)
    wavlm_model = AutoModel.from_pretrained(WAVLM_NAME).to(DEVICE)
    wavlm_model.eval()

    # Cache the selected noise waveforms in memory.
    noise_clips = {}
    records: list[dict[str, Any]] = cast(Any, noise_manifest).to_dict("records")
    for row in records:
        category = str(row["category"])
        path = resolve_path(row["local_path"])
        noise_clips.setdefault(category, []).append({
            "path": str(path),
            "audio": load_audio(path)
        })

    predictions_path = OUTPUT_DIR / "per_recording_predictions.csv"
    assignments_path = OUTPUT_DIR / "noise_assignments.csv"

    experiment_id = (
        f"limit{args.limit}_snrs{'-'.join(map(str, sorted(args.snrs)))}"
        f"_noise{'-'.join(sorted(args.noise_types))}"
    )
    checkpoint_path = CHECKPOINT_DIR / f"{experiment_id}.csv"

    if args.resume and checkpoint_path.is_file():
        predictions = pd.read_csv(checkpoint_path).to_dict("records")
        completed = {
            (
                str(row["audio_path"]),
                str(row["noise_type"]),
                int(row["snr_db"])
            )
            for row in predictions
        }
        print(f"Resuming: {len(predictions)} existing prediction rows.")
    else:
        predictions = []
        completed = set()

    assignments = []
    start_time = time.time()
    total_conditions = (
        len(manifest) * len(args.noise_types) * len(args.snrs)
    )
    done = 0

    for recording_index, row in enumerate(
        manifest.itertuples(index=False),
        start=1
    ):
        audio_path = resolve_path(row.audio_path)
        speaker_id = str(row.speaker_id)

        if not audio_path.is_file():
            raise FileNotFoundError(f"Test recording missing: {audio_path}")

        clean = load_audio(audio_path)

        for noise_type in args.noise_types:
            # One deterministic noise clip and segment per recording/category.
            rng = np.random.default_rng(
                stable_seed(f"{row.audio_path}|{noise_type}|noise-selection")
            )
            candidates = noise_clips[noise_type]
            selected = candidates[int(rng.integers(0, len(candidates)))]

            noise, offset = prepare_noise(
                selected["audio"],
                len(clean),
                rng
            )

            assignment = {
                "audio_path": str(row.audio_path),
                "speaker_id": speaker_id,
                "noise_type": noise_type,
                "noise_path": selected["path"],
                "noise_offset_samples": offset,
                "sample_rate": SAMPLE_RATE
            }
            assignments.append(assignment)

            for snr_db in args.snrs:
                key = (str(row.audio_path), noise_type, int(snr_db))

                if key in completed:
                    continue

                noisy = mix_at_snr(clean, noise, int(snr_db))

                # Both systems receive the exact same noisy waveform.
                mfcc_vector = extract_mfcc_from_audio(noisy).reshape(1, -1)
                wavlm_vector = extract_wavlm_embedding(
                    noisy, extractor, wavlm_model
                ).reshape(1, -1)

                mfcc_prediction = str(
                    mfcc_classifier.predict(mfcc_vector)[0]
                )
                wavlm_prediction = str(
                    wavlm_classifier.predict(wavlm_vector)[0]
                )

                predictions.append({
                    "audio_path": str(row.audio_path),
                    "speaker_id": speaker_id,
                    "noise_type": noise_type,
                    "snr_db": int(snr_db),
                    "model": "MFCC+SVM",
                    "true_speaker": speaker_id,
                    "predicted_speaker": mfcc_prediction,
                    "correct": mfcc_prediction == speaker_id
                })

                predictions.append({
                    "audio_path": str(row.audio_path),
                    "speaker_id": speaker_id,
                    "noise_type": noise_type,
                    "snr_db": int(snr_db),
                    "model": "WavLM+SVM",
                    "true_speaker": speaker_id,
                    "predicted_speaker": wavlm_prediction,
                    "correct": wavlm_prediction == speaker_id
                })

                done += 1

                # Save progress after every condition so an interrupted run
                # can be resumed without losing completed predictions.
                pd.DataFrame(predictions).to_csv(
                    checkpoint_path, index=False
                )

                if done % 2 == 0 or done == 1:
                    elapsed = time.time() - start_time
                    print(
                        f"New conditions: {done}/{total_conditions}; "
                        f"recording {recording_index}/{len(manifest)}; "
                        f"elapsed {elapsed / 60:.1f} min"
                    )

    predictions_df = pd.DataFrame(predictions)
    if predictions_df.empty:
        raise RuntimeError("No predictions were generated.")

    predictions_df.to_csv(predictions_path, index=False)

    # Remove duplicate rows if a resumed checkpoint contains repeated keys.
    predictions_df = predictions_df.drop_duplicates(
        subset=["audio_path", "noise_type", "snr_db", "model"],
        keep="last"
    )

    summary_rows = []
    for key, group in predictions_df.groupby(["noise_type", "snr_db", "model"]):
        noise_type, snr_db, model_name = cast(tuple[Any, Any, Any], key)
        summary_rows.append({
            "noise_type": noise_type,
            "snr_db": int(snr_db),
            "model": model_name,
            "recordings": len(group),
            "accuracy": accuracy_score(
                group["true_speaker"], group["predicted_speaker"]
            ),
            "macro_f1": f1_score(
                group["true_speaker"],
                group["predicted_speaker"],
                labels=sorted(
                    pd.read_csv(TEST_MANIFEST)["speaker_id"].astype(str).unique()
                ),
                average="macro",
                zero_division=ZERO_DIVISION
            )
        })

    summary = pd.DataFrame(summary_rows).sort_values(
        ["noise_type", "snr_db", "model"]
    )
    summary.to_csv(OUTPUT_DIR / "summary_metrics.csv", index=False)

    pd.DataFrame(assignments).drop_duplicates(
        subset=["audio_path", "noise_type"]
    ).to_csv(assignments_path, index=False)

    config = {
        "test_manifest": str(TEST_MANIFEST),
        "noise_manifest": str(NOISE_MANIFEST),
        "wavlm_model": WAVLM_NAME,
        "sample_rate": SAMPLE_RATE,
        "snr_levels_db": args.snrs,
        "noise_types": args.noise_types,
        "test_recordings_this_run": len(manifest),
        "device": str(DEVICE),
        "noise_mixing": "power-based SNR; no clipping or peak normalization",
        "note": (
            "Use --resume to continue from the checkpoint CSV. "
            "For a new experiment, remove only the noise_robustness output "
            "folder after backing up any results you want to retain."
        )
    }

    with open(OUTPUT_DIR / "evaluation_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("\nEvaluation finished.")
    print(f"Summary: {OUTPUT_DIR / 'summary_metrics.csv'}")
    print(f"Predictions: {predictions_path}")
    print(f"Noise assignments: {assignments_path}")
    print(f"Config: {OUTPUT_DIR / 'evaluation_config.json'}")
    print("\nSummary metrics:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
