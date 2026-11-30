
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
manifest = ROOT / "data" / "manifests" / "voxceleb50_manifest_candidate.csv"

df = pd.read_csv(manifest)

# 1. Check all speakers appear in both splits
all_speakers = set(df["speaker_id"].unique())
train_speakers = set(df.loc[df["split"] == "train", "speaker_id"])
test_speakers = set(df.loc[df["split"] == "test", "speaker_id"])

# 2. Check source-video leakage
video_split_counts = df.groupby(
    ["speaker_id", "video_id"]
)["split"].nunique()
leaked = int((video_split_counts > 1).sum())

# 3. Check audio files exist
missing = [
    p for p in df["audio_path"]
    if not (ROOT / p).is_file()
]

# 4. Check duplicate manifest rows
duplicates = int(df.duplicated(
    subset=["audio_path"]
).sum())

print("=== CANDIDATE VALIDATION ===")
print("Total recordings:", len(df))
print("Speakers:", len(all_speakers))
print("Train speakers:", len(train_speakers))
print("Test speakers:", len(test_speakers))
print("Source videos in both splits:", leaked)
print("Missing audio files:", len(missing))
print("Duplicate audio paths:", duplicates)

passed = (
    len(all_speakers) == 50
    and train_speakers == all_speakers
    and test_speakers == all_speakers
    and leaked == 0
    and len(missing) == 0
    and duplicates == 0
)

print("\nRESULT:", "PASS" if passed else "FAIL")

if missing:
    print("First missing paths:", missing[:5])

if not passed:
    raise SystemExit("Candidate validation failed.")
