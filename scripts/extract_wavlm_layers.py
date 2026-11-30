"""Extract per-layer WavLM statistics (improvement D).

For every recording, saves mean- and std-pooled frame features from all 13
hidden states of wavlm-base-plus (CNN output + 12 transformer layers).
One extraction pass lets train_wavlm_layers.py compare every layer and
layer combination without touching the audio again.

Output: data/features/wavlm_layers/wavlm_layers.npz
    X_mean: (N, 13, 768) float16
    X_std:  (N, 13, 768) float16
    y, split, audio_paths, manifest_indices

Resumable: progress is checkpointed to memory-mapped .npy files.
"""

from pathlib import Path
import argparse
import hashlib
import json

import librosa
import numpy as np
import pandas as pd
import torch
from transformers import AutoFeatureExtractor, AutoModel


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = (
    ROOT / "data" / "manifests"
    / "voxceleb50_manifest_candidate.csv"
)
OUTPUT_DIR = ROOT / "data" / "features" / "wavlm_layers"

MODEL_NAME = "microsoft/wavlm-base-plus"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_INTERVAL = 50
NUM_LAYERS = 13
EMBEDDING_DIM = 768


def extract_layer_stats(audio_path, extractor, model):
    """Return (mean, std) arrays of shape (13, 768) for one recording."""
    audio, _ = librosa.load(str(audio_path), sr=16000, mono=True)

    inputs = extractor(audio, sampling_rate=16000, return_tensors="pt")
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True)

    # (13, T, 768) after dropping the batch dimension.
    hidden = torch.stack(outputs.hidden_states, dim=0).squeeze(1).float()
    mean = hidden.mean(dim=1)
    std = hidden.std(dim=1)

    return mean.cpu().numpy(), std.cpu().numpy()


def resolve(path_value):
    path = Path(str(path_value))
    return path if path.is_absolute() else ROOT / path


def main():
    parser = argparse.ArgumentParser(
        description="Extract per-layer WavLM statistics (resumable)."
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Process first N recordings; 0 means all recordings.",
    )
    args = parser.parse_args()

    if args.limit < 0:
        raise ValueError("--limit cannot be negative.")
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST)
    if args.limit > 0:
        manifest = manifest.head(args.limit)
    manifest = manifest.reset_index(drop=True)
    n = len(manifest)

    run_name = "test" if args.limit > 0 else "full"
    mean_path = OUTPUT_DIR / f"{run_name}_mean_work.npy"
    std_path = OUTPUT_DIR / f"{run_name}_std_work.npy"
    status_path = OUTPUT_DIR / f"{run_name}_status.npy"
    progress_path = OUTPUT_DIR / f"{run_name}_progress.json"
    final_path = OUTPUT_DIR / (
        "wavlm_layers_test.npz" if args.limit > 0 else "wavlm_layers.npz"
    )

    metadata = {
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "row_count": n,
        "model": MODEL_NAME,
        "layers": NUM_LAYERS,
    }
    shape = (n, NUM_LAYERS, EMBEDDING_DIM)

    if progress_path.exists():
        saved = json.loads(progress_path.read_text(encoding="utf-8"))
        if saved != metadata:
            raise RuntimeError(
                "Checkpoint settings differ from this run. "
                "Inspect or delete the checkpoint files first."
            )
        mean_work = np.load(mean_path, mmap_mode="r+")
        std_work = np.load(std_path, mmap_mode="r+")
        status = np.load(status_path, mmap_mode="r+")
        print("Resuming existing checkpoint.")
    else:
        mean_work = np.lib.format.open_memmap(
            mean_path, mode="w+", dtype=np.float16, shape=shape)
        std_work = np.lib.format.open_memmap(
            std_path, mode="w+", dtype=np.float16, shape=shape)
        # 0 = pending, 1 = success, 2 = failed
        status = np.lib.format.open_memmap(
            status_path, mode="w+", dtype=np.uint8, shape=(n,))
        status[:] = 0
        progress_path.write_text(json.dumps(metadata, indent=2),
                                 encoding="utf-8")

    pending = np.flatnonzero(status == 0)
    print("Device:", DEVICE)
    print("Recordings:", n, "| remaining:", len(pending))

    if len(pending) > 0:
        print("Loading WavLM model...")
        extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
        model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()

        for position, index in enumerate(pending, start=1):
            audio_path = resolve(manifest.at[index, "audio_path"])
            try:
                mean, std = extract_layer_stats(audio_path, extractor, model)
                if not (np.isfinite(mean).all() and np.isfinite(std).all()):
                    raise ValueError("Non-finite values in embedding.")
                mean_work[index] = mean
                std_work[index] = std
                status[index] = 1
            except Exception as exc:
                status[index] = 2
                print(f"\nERROR at row {index}: {audio_path}\n{exc}")

            if position % CHECKPOINT_INTERVAL == 0 or position == len(pending):
                mean_work.flush()
                std_work.flush()
                status.flush()
                print(
                    f"Progress: {int(np.count_nonzero(status))}/{n} | "
                    f"failed: {int(np.count_nonzero(status == 2))}",
                    flush=True,
                )

    ok = np.flatnonzero(status == 1)
    if len(ok) == 0:
        raise RuntimeError("No embeddings were extracted successfully.")

    rows = manifest.iloc[ok]
    np.savez(
        final_path,
        X_mean=np.asarray(mean_work[ok]),
        X_std=np.asarray(std_work[ok]),
        y=rows["speaker_id"].to_numpy(dtype=str),
        split=rows["split"].to_numpy(dtype=str),
        audio_paths=np.array([str(resolve(p)) for p in rows["audio_path"]],
                             dtype=str),
        manifest_indices=ok,
    )

    print("\nExtraction finished.")
    print("Successful:", len(ok), "| failed:", int(np.count_nonzero(status == 2)))
    print("Saved:", final_path)


if __name__ == "__main__":
    main()
