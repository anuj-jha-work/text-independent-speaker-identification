
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data" / "manifests" / "voxceleb50_manifest.csv"
OUTPUT = ROOT / "data" / "manifests" / "voxceleb50_manifest_candidate.csv"

TEST_RATIO = 0.20
SEED = 42

df = pd.read_csv(INPUT)

required = {"audio_path", "speaker_id", "video_id", "split"}
if not required.issubset(df.columns):
    raise ValueError(f"Manifest must contain: {sorted(required)}")

rng = np.random.default_rng(SEED)
assignments = {}

for speaker, group in df.groupby("speaker_id"):
    # Number of recordings contributed by each source video
    video_sizes = group.groupby("video_id").size()
    videos = video_sizes.index.to_numpy()
    sizes = video_sizes.to_numpy()

    if len(videos) < 2:
        raise ValueError(
            f"{speaker} has fewer than 2 videos; cannot create "
            "a video-disjoint train/test split."
        )

    # Randomize ties while keeping the process reproducible
    order = rng.permutation(len(videos))
    videos = videos[order]
    sizes = sizes[order]

    # Greedily select whole videos to approach the target test count.
    target = max(1, round(len(group) * TEST_RATIO))
    selected = []
    current = 0

    for video, size in sorted(
        zip(videos, sizes), key=lambda item: item[1], reverse=True
    ):
        if len(selected) >= len(videos) - 1:
            break

        # Add this video only if it improves the distance to target
        if abs(current + size - target) < abs(current - target):
            selected.append(video)
            current += size

    # Guarantee at least one test video
    if not selected:
        smallest_idx = int(np.argmin(sizes))
        selected = [videos[smallest_idx]]

    # If all videos were selected, move one back to training
    if len(selected) == len(videos):
        selected.pop()

    test_videos = set(selected)

    for video in videos:
        assignments[(speaker, video)] = (
            "test" if video in test_videos else "train"
        )

df["split"] = [
    assignments[(speaker, video)]
    for speaker, video in zip(df["speaker_id"], df["video_id"])
]

# Validate speaker coverage and source-video separation
if set(df["split"]) != {"train", "test"}:
    raise RuntimeError("Both train and test splits must exist.")

coverage = df.groupby("split")["speaker_id"].nunique()
if coverage.get("train", 0) != df["speaker_id"].nunique():
    raise RuntimeError("Some speakers are missing from training.")
if coverage.get("test", 0) != df["speaker_id"].nunique():
    raise RuntimeError("Some speakers are missing from testing.")

leakage = df.groupby(["speaker_id", "video_id"])["split"].nunique()
if (leakage > 1).any():
    raise RuntimeError("Source-video leakage detected.")

# Save to a new file; do not overwrite the original
df.to_csv(OUTPUT, index=False)

summary = (
    df.groupby(["speaker_id", "split"])
    .size()
    .unstack(fill_value=0)
)
summary["total"] = summary["train"] + summary["test"]
summary["test_pct"] = (
    100 * summary["test"] / summary["total"]
).round(1)

print(f"Candidate saved to: {OUTPUT}")
print(f"Speakers: {df['speaker_id'].nunique()}")
print(f"Total recordings: {len(df)}")
print(f"Train recordings: {(df['split'] == 'train').sum()}")
print(f"Test recordings: {(df['split'] == 'test').sum()}")
print("Videos appearing in both splits:", int((leakage > 1).sum()))
print("\nLowest test proportions:")
print(summary.sort_values("test_pct").head(10).to_string())
print("\nHighest test proportions:")
print(summary.sort_values("test_pct", ascending=False).head(10).to_string())

print("\nCandidate generated. Original manifest was not modified.")
