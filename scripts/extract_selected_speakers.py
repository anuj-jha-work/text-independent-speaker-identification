
import csv
import zipfile
from pathlib import Path

PROJECT = Path.cwd()
ZIP_PATH = PROJECT / "data" / "archives" / "vox1" / "vox1_dev_wav.zip"
SPEAKERS_CSV = PROJECT / "data" / "manifests" / "selected_speakers.csv"
OUTPUT_DIR = PROJECT / "data" / "wav"

# Read the selected speaker IDs.
with SPEAKERS_CSV.open("r", newline="", encoding="utf-8-sig") as f:
    selected = {
        row["VoxCeleb1 ID"].strip()
        for row in csv.DictReader(f)
        if row.get("VoxCeleb1 ID", "").strip()
    }

if len(selected) != 50:
    raise ValueError(f"Expected 50 selected speakers, found {len(selected)}.")

print(f"Selected speakers: {len(selected)}")
print("Opening ZIP archive. This may take a little while...")

with zipfile.ZipFile(ZIP_PATH, "r") as archive:
    members = archive.infolist()
    matching = []

    for info in members:
        parts = Path(info.filename).parts

        # Expected archive layout: wav/speaker_id/video_id/file.wav
        if (
            len(parts) >= 4
            and parts[0] == "wav"
            and parts[1] in selected
            and parts[-1].lower().endswith(".wav")
            and not info.is_dir()
        ):
            matching.append(info)

    found = {Path(info.filename).parts[1] for info in matching}
    missing = selected - found

    print(f"Selected speakers found in archive: {len(found)}")
    print(f"Matching WAV files: {len(matching)}")

    if missing:
        print("Speakers with no WAV files found:")
        print(", ".join(sorted(missing)))

    if not matching:
        raise RuntimeError("No matching WAV files found; nothing was extracted.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for index, info in enumerate(matching, start=1):
        # Remove the initial "wav" component to avoid an extra nested folder.
        relative = Path(*Path(info.filename).parts[1:])
        destination = (OUTPUT_DIR / relative).resolve()

        # Ensure archive paths cannot write outside the output folder.
        if not destination.is_relative_to(OUTPUT_DIR.resolve()):
            raise RuntimeError(f"Unsafe archive path: {info.filename}")

        destination.parent.mkdir(parents=True, exist_ok=True)

        with archive.open(info, "r") as source, destination.open("wb") as target:
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                target.write(chunk)

        if index % 100 == 0 or index == len(matching):
            print(f"Extracted {index}/{len(matching)} WAV files")

print(f"Finished. Audio is in: {OUTPUT_DIR}")
