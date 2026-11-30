
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

embedding_file = (
    ROOT / "data" / "features" / "wavlm"
    / "wavlm_embeddings.npz"
)
manifest_file = (
    ROOT / "data" / "manifests"
    / "voxceleb50_manifest_candidate.csv"
)

# Load saved embeddings and manifest
data = np.load(embedding_file, allow_pickle=True)
manifest = pd.read_csv(manifest_file)

X = data["X"]
y = data["y"].astype(str)
splits = data["split"].astype(str)
paths = data["audio_paths"].astype(str)
indices = data["manifest_indices"].astype(int)

print("=== EMBEDDING VALIDATION ===")
print("Embedding shape:", X.shape)
print("Number of labels:", len(y))
print("Number of paths:", len(paths))
print("Manifest rows:", len(manifest))

# Check array lengths
assert len(X) == len(y) == len(splits) == len(paths) == len(indices)
assert X.shape[1] == 768
assert np.isfinite(X).all(), "Embeddings contain NaN or infinity"

# Verify manifest row references
assert np.all(indices >= 0)
assert np.all(indices < len(manifest))


def normalize_path(path):
    from pathlib import Path

    path = str(path).replace("\\", "/").strip()

    # Convert absolute paths inside this project to
    # project-relative paths.
    root = str(ROOT).replace("\\", "/").rstrip("/")

    if path.lower().startswith((root + "/").lower()):
        path = path[len(root) + 1:]

    return path.lower()


expected_paths = (
    manifest.iloc[indices]["audio_path"]
    .astype(str).to_numpy()
)
expected_labels = (
    manifest.iloc[indices]["speaker_id"]
    .astype(str).to_numpy()
)
expected_splits = (
    manifest.iloc[indices]["split"]
    .astype(str).to_numpy()
)

path_match = np.array([
    normalize_path(a) == normalize_path(b)
    for a, b in zip(paths, expected_paths)
])

label_match = y == expected_labels
split_match = splits == expected_splits

print("\n=== MAPPING CHECKS ===")
print("Audio paths match:", path_match.all())
print("Speaker labels match:", label_match.all())
print("Dataset splits match:", split_match.all())

print("\n=== DATASET SUMMARY ===")
print("Unique speakers:", len(np.unique(y)))
print("Split counts:")
print(pd.Series(splits).value_counts().to_string())

print("\nNon-finite values:", np.size(X) - np.isfinite(X).sum())
print("Duplicate audio paths:", len(paths) - len(set(paths)))

if not path_match.all():
    print("Path mismatches:", np.where(~path_match)[0][:10])

if not label_match.all():
    print("Label mismatches:", np.where(~label_match)[0][:10])

if not split_match.all():
    print("Split mismatches:", np.where(~split_match)[0][:10])

print("\nValidation checks finished.")
