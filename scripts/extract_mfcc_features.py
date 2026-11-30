
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import librosa

# Project root: parent of the scripts folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "voxceleb50_manifest_candidate.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "features"
OUTPUT_PATH = OUTPUT_DIR / "mfcc_features.npz"


def extract_mfcc(audio_path):
    """Extract 160 fixed-length MFCC summary features from one WAV file.

    Feature layout (160-dim):
      - 40 MFCC means
      - 40 MFCC standard deviations
      - 40 first-order delta (Δ) means   — rate of spectral change
      - 40 second-order delta (ΔΔ) means — acceleration of spectral change
    """

    audio, sample_rate = librosa.load(
        str(audio_path),
        sr=16000,
        mono=True
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40,
        n_fft=400,
        hop_length=160,
        n_mels=80
    )

    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    # 40 mean + 40 std + 40 Δ-mean + 40 ΔΔ-mean = 160 features
    return np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(mfcc_delta, axis=1),
        np.mean(mfcc_delta2, axis=1),
    ])


def resolve_audio_path(value):
    """Resolve paths stored in the manifest."""

    path = Path(str(value))

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N rows for testing; 0 means all rows."
    )
    args = parser.parse_args()

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = {"audio_path", "speaker_id", "split"}
    missing_columns = required_columns - set(manifest.columns)

    if missing_columns:
        raise ValueError(
            f"Manifest is missing columns: {sorted(missing_columns)}"
        )

    if args.limit > 0:
        manifest = manifest.head(args.limit).copy()

    features = []
    speaker_labels = []
    splits = []
    audio_paths = []

    total = len(manifest)
    errors = []

    print(f"Manifest: {MANIFEST_PATH}")
    print(f"Recordings to process: {total}")

    for index, row in enumerate(
        manifest.to_dict("records"),
        start=1
    ):
        audio_path = resolve_audio_path(row["audio_path"])

        try:
            if not audio_path.is_file():
                raise FileNotFoundError(
                    f"Audio file not found: {audio_path}"
                )

            feature_vector = extract_mfcc(audio_path)

            if feature_vector.shape != (160,):
                raise ValueError(
                    f"Expected 160 features, got {feature_vector.shape}"
                )

            if not np.isfinite(feature_vector).all():
                raise ValueError("Feature vector contains NaN or infinity")

            features.append(feature_vector)
            speaker_labels.append(str(row["speaker_id"]))
            splits.append(str(row["split"]))
            audio_paths.append(str(audio_path))

        except Exception as error:
            errors.append((str(audio_path), str(error)))
            print(f"\nERROR: {audio_path}\n{error}")

        if index % 100 == 0 or index == total:
            print(
                f"Processed {index}/{total} rows; "
                f"successful features: {len(features)}; "
                f"errors: {len(errors)}"
            )

    if not features:
        raise RuntimeError(
            "No features were extracted. Check the audio paths and errors."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_PATH,
        X=np.asarray(features, dtype=np.float32),
        y=np.asarray(speaker_labels, dtype=str),
        split=np.asarray(splits, dtype=str),
        audio_paths=np.asarray(audio_paths, dtype=str)
    )

    print("\nFeature extraction finished. (160-dim: 40 MFCC + 40 std + 40 delta + 40 delta2)")
    print(f"Feature matrix shape: {np.asarray(features).shape}")
    print(f"Successful recordings: {len(features)}")
    print(f"Failed recordings: {len(errors)}")
    print(f"Features saved to: {OUTPUT_PATH}")

    if errors:
        error_path = OUTPUT_DIR / "mfcc_extraction_errors.csv"
        pd.DataFrame(
            errors,
            columns=["audio_path", "error"]
        ).to_csv(error_path, index=False)

        print(f"Error log saved to: {error_path}")


if __name__ == "__main__":
    main()
