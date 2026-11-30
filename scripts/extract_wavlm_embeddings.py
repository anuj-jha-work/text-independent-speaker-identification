
from pathlib import Path
import argparse
import hashlib
import json

import librosa
import numpy as np
import pandas as pd
import torch
from transformers import AutoFeatureExtractor, AutoModel


# Project configuration
ROOT = Path(__file__).resolve().parent.parent
MANIFEST = (
    ROOT / "data" / "manifests"
    / "voxceleb50_manifest_candidate.csv"
)
OUTPUT_DIR = ROOT / "data" / "features" / "wavlm"

MODEL_NAME = "microsoft/wavlm-base-plus"
DEVICE = torch.device("cpu")
CHECKPOINT_INTERVAL = 25
EMBEDDING_DIM = 768


def extract_embedding(audio_path, extractor, model):
    """Extract one frozen WavLM embedding from an audio file."""
    audio, _ = librosa.load(
        str(audio_path),
        sr=16000,
        mono=True,
    )

    inputs = extractor(
        audio,
        sampling_rate=16000,
        return_tensors="pt",
    )
    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model(**inputs)

    # Mean-pool the frame-level representations.
    embedding = outputs.last_hidden_state.mean(dim=1).squeeze(0)

    return embedding.cpu().numpy().astype(np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Extract WavLM embeddings with resume support."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process first N recordings; 0 means all recordings.",
    )
    args = parser.parse_args()

    if args.limit < 0:
        raise ValueError("--limit cannot be negative.")

    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST)
    required = {"audio_path", "speaker_id", "split"}

    if not required.issubset(manifest.columns):
        raise ValueError(f"Manifest must contain columns: {required}")

    if args.limit > 0:
        manifest = manifest.head(args.limit).copy()

    manifest = manifest.reset_index(drop=True)

    # Keep small test runs separate from the full extraction.
    run_name = "test" if args.limit > 0 else "full"

    work_path = OUTPUT_DIR / f"wavlm_{run_name}_work.npy"
    status_path = OUTPUT_DIR / f"wavlm_{run_name}_status.npy"
    progress_path = OUTPUT_DIR / f"wavlm_{run_name}_progress.json"

    if args.limit > 0:
        final_path = OUTPUT_DIR / "wavlm_embeddings_test.npz"
    else:
        final_path = OUTPUT_DIR / "wavlm_embeddings.npz"

    errors_path = OUTPUT_DIR / f"wavlm_{run_name}_errors.csv"

    # Checkpoint identity: don't accidentally resume the wrong run.
    manifest_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    metadata = {
        "manifest_sha256": manifest_hash,
        "row_count": len(manifest),
        "limit": args.limit,
        "model": MODEL_NAME,
    }

    if progress_path.exists():
        saved_metadata = json.loads(
            progress_path.read_text(encoding="utf-8")
        )

        if saved_metadata != metadata:
            raise RuntimeError(
                "Checkpoint settings differ from this run. "
                "Stop and inspect the checkpoint files before continuing."
            )

        if not work_path.exists() or not status_path.exists():
            raise RuntimeError(
                "Checkpoint metadata exists, but a work file is missing."
            )

        work = np.load(work_path, mmap_mode="r+")
        status = np.load(status_path, mmap_mode="r+")

        if work.shape != (len(manifest), EMBEDDING_DIM):
            raise RuntimeError("Embedding checkpoint has an unexpected shape.")

        if status.shape != (len(manifest),):
            raise RuntimeError("Status checkpoint has an unexpected shape.")

        print("Resuming existing checkpoint.")

    else:
        if work_path.exists() or status_path.exists():
            raise RuntimeError(
                "Work files exist without matching checkpoint metadata. "
                "Inspect them before starting a new run."
            )

        # Memory-mapped files avoid holding the complete matrix in RAM.
        work = np.lib.format.open_memmap(
            work_path,
            mode="w+",
            dtype=np.float32,
            shape=(len(manifest), EMBEDDING_DIM),
        )

        status = np.lib.format.open_memmap(
            status_path,
            mode="w+",
            dtype=np.uint8,
            shape=(len(manifest),),
        )

        # 0 = pending, 1 = success, 2 = failed
        status[:] = 0
        work.flush()
        status.flush()

        progress_path.write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

    pending_indices = np.flatnonzero(status == 0)

    print("Device:", DEVICE)
    print("Run:", run_name)
    print("Recordings in this run:", len(manifest))
    print("Already processed:", int(np.count_nonzero(status)))
    print("Remaining:", len(pending_indices))
    print("Checkpoint interval:", CHECKPOINT_INTERVAL)

    if len(pending_indices) > 0:
        print("Loading WavLM model...")

        extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
        model = AutoModel.from_pretrained(MODEL_NAME)
        model.to(DEVICE)
        model.eval()

        completed_since_checkpoint = 0

        for position, index in enumerate(pending_indices, start=1):
            row = manifest.iloc[index]
            audio_path = Path(str(row["audio_path"]))

            if not audio_path.is_absolute():
                audio_path = ROOT / audio_path

            try:
                if not audio_path.is_file():
                    raise FileNotFoundError(str(audio_path))

                embedding = extract_embedding(
                    audio_path,
                    extractor,
                    model,
                )

                if embedding.shape != (EMBEDDING_DIM,):
                    raise ValueError(
                        f"Expected shape ({EMBEDDING_DIM},), "
                        f"got {embedding.shape}"
                    )

                if not np.isfinite(embedding).all():
                    raise ValueError("Embedding contains NaN or infinity.")

                work[index] = embedding
                status[index] = 1

            except Exception as exc:
                status[index] = 2
                print(
                    f"\nERROR at manifest row {index}: "
                    f"{audio_path}\n{exc}"
                )

            completed_since_checkpoint += 1

            should_save = (
                completed_since_checkpoint >= CHECKPOINT_INTERVAL
                or position == len(pending_indices)
            )

            if should_save:
                work.flush()
                status.flush()

                # Save a compact error report for failed recordings.
                failed_indices = np.flatnonzero(status == 2)
                error_rows = []

                for failed_index in failed_indices:
                    failed_row = manifest.iloc[failed_index]
                    failed_path = Path(str(failed_row["audio_path"]))

                    if not failed_path.is_absolute():
                        failed_path = ROOT / failed_path

                    error_rows.append({
                        "manifest_index": int(failed_index),
                        "audio_path": str(failed_path),
                    })

                if error_rows:
                    pd.DataFrame(error_rows).to_csv(
                        errors_path,
                        index=False,
                    )
                elif errors_path.exists():
                    errors_path.unlink()

                successful_count = int(np.count_nonzero(status == 1))
                failed_count = int(np.count_nonzero(status == 2))
                processed_count = int(np.count_nonzero(status))

                print(
                    f"Progress: {processed_count}/{len(manifest)} | "
                    f"successful: {successful_count} | "
                    f"failed: {failed_count}"
                )

                completed_since_checkpoint = 0

    # Export successful recordings only.
    successful_indices = np.flatnonzero(status == 1)

    if len(successful_indices) == 0:
        raise RuntimeError(
            "No embeddings were extracted successfully. "
            "Check the audio files and error report."
        )

    successful_rows = manifest.iloc[successful_indices]

    np.savez_compressed(
        final_path,
        X=np.asarray(work[successful_indices], dtype=np.float32),
        y=successful_rows["speaker_id"].astype(str).to_numpy(),
        split=successful_rows["split"].astype(str).to_numpy(),
        audio_paths=np.asarray([
            str(
                Path(str(path))
                if Path(str(path)).is_absolute()
                else ROOT / str(path)
            )
            for path in successful_rows["audio_path"]
        ]),
        manifest_indices=successful_indices,
    )

    print("\nExtraction finished.")
    print("Embedding matrix shape:", (len(successful_indices), EMBEDDING_DIM))
    print("Successful recordings:", len(successful_indices))
    print("Failed recordings:", int(np.count_nonzero(status == 2)))
    print("Saved embeddings:", final_path)
    print("Checkpoint files retained for recovery.")


if __name__ == "__main__":
    main()
