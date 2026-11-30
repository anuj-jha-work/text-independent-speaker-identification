
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path.cwd()
AUDIO_DIR = PROJECT / "data" / "wav"
SPEAKERS_CSV = PROJECT / "data" / "manifests" / "selected_speakers.csv"
OUTPUT_CSV = PROJECT / "data" / "manifests" / "voxceleb50_manifest.csv"

SEED = 42
TEST_FRACTION = 0.20

# Read the selected 50 speakers.
with SPEAKERS_CSV.open("r", newline="", encoding="utf-8-sig") as f:
    selected_speakers = {
        row["VoxCeleb1 ID"].strip()
        for row in csv.DictReader(f)
    }

if len(selected_speakers) != 50:
    raise ValueError(f"Expected 50 speakers, found {len(selected_speakers)}.")

# Group audio paths by speaker and source video.
groups = defaultdict(lambda: defaultdict(list))

for path in AUDIO_DIR.glob("*/*/*.wav"):
    speaker_id = path.parent.parent.name
    video_id = path.parent.name

    if speaker_id in selected_speakers:
        groups[speaker_id][video_id].append(path)

missing = selected_speakers - set(groups)
if missing:
    raise ValueError(f"Speakers with no audio: {sorted(missing)}")

rng = random.Random(SEED)
rows = []

for speaker_id in sorted(selected_speakers):
    videos = sorted(groups[speaker_id])

    if len(videos) < 2:
        raise ValueError(
            f"{speaker_id} has only {len(videos)} source video(s); "
            "cannot make a video-independent train/test split."
        )

    # Shuffle source videos deterministically, then assign whole videos.
    shuffled_videos = videos.copy()
    rng.shuffle(shuffled_videos)

    n_test = max(1, round(len(shuffled_videos) * TEST_FRACTION))
    n_test = min(n_test, len(shuffled_videos) - 1)

    test_videos = set(shuffled_videos[:n_test])

    for video_id in videos:
        split = "test" if video_id in test_videos else "train"

        for path in sorted(groups[speaker_id][video_id]):
            rows.append({
                "audio_path": path.relative_to(PROJECT).as_posix(),
                "speaker_id": speaker_id,
                "video_id": video_id,
                "split": split,
            })

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["audio_path", "speaker_id", "video_id", "split"],
    )
    writer.writeheader()
    writer.writerows(rows)

# Validate the split: no video may appear in both sets.
video_splits = defaultdict(set)
for row in rows:
    video_splits[(row["speaker_id"], row["video_id"])].add(row["split"])

if any(len(splits) != 1 for splits in video_splits.values()):
    raise RuntimeError("Leakage check failed: a source video crosses splits.")

speaker_splits = defaultdict(set)
for row in rows:
    speaker_splits[row["speaker_id"]].add(row["split"])

if any(splits != {"train", "test"} for splits in speaker_splits.values()):
    raise RuntimeError("Every speaker must appear in both train and test.")

recording_counts = Counter(row["split"] for row in rows)
speaker_counts = Counter(
    (row["split"], row["speaker_id"]) for row in rows
)

print(f"Manifest saved: {OUTPUT_CSV}")
print(f"Random seed: {SEED}")
print(f"Speakers: {len(selected_speakers)}")
print(f"Source videos: {len(video_splits)}")
print(f"Total recordings: {len(rows)}")
print(f"Training recordings: {recording_counts['train']}")
print(f"Testing recordings: {recording_counts['test']}")
print("Leakage check passed: source videos stay within one split.")

print("\nRecordings per split for the first five speakers:")
for speaker_id in sorted(selected_speakers)[:5]:
    print(
        f"{speaker_id}: "
        f"train={speaker_counts[('train', speaker_id)]}, "
        f"test={speaker_counts[('test', speaker_id)]}"
    )
