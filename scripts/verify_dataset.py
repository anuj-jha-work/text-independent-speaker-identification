
import csv
import wave
from collections import Counter
from pathlib import Path

PROJECT = Path.cwd()
AUDIO_DIR = PROJECT / "data" / "wav"
SPEAKERS_CSV = PROJECT / "data" / "manifests" / "selected_speakers.csv"

# Load the selected speaker IDs.
with SPEAKERS_CSV.open("r", newline="", encoding="utf-8-sig") as f:
    selected = {
        row["VoxCeleb1 ID"].strip()
        for row in csv.DictReader(f)
    }

# Count WAV files for each speaker.
counts = Counter()
for wav_path in AUDIO_DIR.glob("*/*/*.wav"):
    counts[wav_path.parts[-3]] += 1

print(f"Selected speakers: {len(selected)}")
print(f"Speakers with extracted audio: {len(counts)}")
print(f"Total WAV recordings: {sum(counts.values())}")

missing = sorted(selected - set(counts))
unexpected = sorted(set(counts) - selected)

if missing:
    print("Speakers without recordings:", missing)
if unexpected:
    print("Unexpected speaker folders:", unexpected)

print("\nRecordings per speaker (first 10):")
for speaker in sorted(counts)[:10]:
    print(f"{speaker}: {counts[speaker]}")

# Inspect one audio file.
sample_files = list(AUDIO_DIR.glob("*/*/*.wav"))
if sample_files:
    sample = sample_files[0]
    with wave.open(str(sample), "rb") as audio:
        print("\nSample audio:", sample.relative_to(PROJECT))
        print("Sample rate:", audio.getframerate(), "Hz")
        print("Channels:", audio.getnchannels())
        print("Duration:", round(audio.getnframes() / audio.getframerate(), 2), "seconds")

if len(selected) == 50 and len(counts) == 50 and not missing and not unexpected:
    print("\nVerification passed: all 50 selected speakers have audio.")
else:
    print("\nPlease investigate the counts above before training.")
