
from pathlib import Path
import pandas as pd

# Project root is the parent of the scripts folder
ROOT = Path(__file__).resolve().parent.parent

manifest_path = ROOT / "data" / "manifests" / "voxceleb50_manifest.csv"
df = pd.read_csv(manifest_path)

# Count recordings per speaker and split
counts = (
    df.groupby(["speaker_id", "split"])
    .size()
    .unstack(fill_value=0)
)

for split in ["train", "test"]:
    if split not in counts.columns:
        counts[split] = 0

counts["total"] = counts["train"] + counts["test"]
counts["test_pct"] = (
    counts["test"] / counts["total"] * 100
).round(1)

print("\n=== CURRENT SPLIT SUMMARY ===")
print(f"Total recordings: {len(df)}")
print(f"Speakers: {df['speaker_id'].nunique()}")
print(f"Training recordings: {(df['split'] == 'train').sum()}")
print(f"Testing recordings: {(df['split'] == 'test').sum()}")

print("\n=== SPEAKERS WITH LOWEST TEST PROPORTIONS ===")
print(counts.sort_values("test_pct").head(10).to_string())

print("\n=== SPEAKERS WITH HIGHEST TEST PROPORTIONS ===")
print(counts.sort_values("test_pct", ascending=False).head(10).to_string())

# A source video must not appear in both splits
video_splits = df.groupby(["speaker_id", "video_id"])["split"].nunique()
leaked_videos = int((video_splits > 1).sum())

print("\n=== VALIDATION ===")
print("Videos appearing in both splits:", leaked_videos)
print(
    "Speakers in training:",
    df.loc[df["split"] == "train", "speaker_id"].nunique()
)
print(
    "Speakers in testing:",
    df.loc[df["split"] == "test", "speaker_id"].nunique()
)

# Show whether each speaker has videos available for both splits
video_counts = (
    df[["speaker_id", "video_id", "split"]]
    .drop_duplicates()
    .groupby(["speaker_id", "split"])
    .size()
    .unstack(fill_value=0)
)

for split in ["train", "test"]:
    if split not in video_counts.columns:
        video_counts[split] = 0

print("\n=== SPEAKERS WITH FEWEST TEST VIDEOS ===")
print(video_counts.sort_values("test").head(10).to_string())

if leaked_videos == 0:
    print("\nPASS: No source-video leakage detected.")
else:
    print("\nWARNING: Source-video leakage detected.")
