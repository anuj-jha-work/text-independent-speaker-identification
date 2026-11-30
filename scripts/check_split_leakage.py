
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

manifest_path = (
    ROOT / "data" / "manifests"
    / "voxceleb50_manifest_candidate.csv"
)

df = pd.read_csv(manifest_path)

print("=== DATASET SPLIT CHECK ===")
print("Total recordings:", len(df))
print("\nSplit counts:")
print(df["split"].value_counts())

print("\nUnique speakers:", df["speaker_id"].nunique())

# Check whether the same video occurs in both splits.
video_splits = df.groupby("video_id")["split"].nunique()
overlapping_videos = video_splits[video_splits > 1]

print("\n=== VIDEO-LEVEL LEAKAGE CHECK ===")
print("Videos appearing in multiple splits:", len(overlapping_videos))

if len(overlapping_videos) > 0:
    print("\nExamples:")
    print(overlapping_videos.head(10))
else:
    print("No video IDs are shared across the splits.")

# Verify each speaker appears in both train and test.
speaker_splits = df.groupby("speaker_id")["split"].nunique()
speakers_missing_a_split = speaker_splits[speaker_splits < 2]

print("\n=== SPEAKER COVERAGE ===")
print("Speakers missing from train or test:", len(speakers_missing_a_split))
