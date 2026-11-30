
import csv
import random
import tarfile
from pathlib import Path

ARCHIVE = Path("data/archives/musan/musan.tar.gz")
OUTPUT_DIR = Path("data/musan_selected")
MANIFEST = Path("data/manifests/musan_selected_manifest.csv")

SEED = 42
CLIPS_PER_CATEGORY = 20
CATEGORIES = ("speech", "music", "noise")

random.seed(SEED)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST.parent.mkdir(parents=True, exist_ok=True)

# Select reproducibly from the WAV files in each category.
with tarfile.open(ARCHIVE, "r:gz") as tar:
    candidates = {category: [] for category in CATEGORIES}

    for member in tar:
        if not member.isfile() or not member.name.lower().endswith(".wav"):
            continue

        for category in CATEGORIES:
            if member.name.startswith(f"musan/{category}/"):
                candidates[category].append(member)
                break

    selected = {}
    for category in CATEGORIES:
        files = sorted(candidates[category], key=lambda m: m.name)
        count = min(CLIPS_PER_CATEGORY, len(files))
        selected[category] = random.Random(SEED + CATEGORIES.index(category)).sample(
            files, count
        )
        print(f"{category}: selected {count} of {len(files)} WAV files")

    # Extract only the selected members.
    rows = []
    for category in CATEGORIES:
        for member in selected[category]:
            relative_path = Path(*member.name.split("/"))
            destination = OUTPUT_DIR / relative_path.relative_to("musan")
            destination.parent.mkdir(parents=True, exist_ok=True)

            source = tar.extractfile(member)
            if source is None:
                raise RuntimeError(f"Could not read {member.name}")

            with source, destination.open("wb") as output:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)

            rows.append({
                "category": category,
                "archive_path": member.name,
                "local_path": destination.as_posix(),
                "size_bytes": destination.stat().st_size,
            })
            print(f"Extracted: {member.name}")

with MANIFEST.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=["category", "archive_path", "local_path", "size_bytes"]
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"\nExtraction complete: {len(rows)} files")
print(f"Manifest: {MANIFEST}")
print(f"Output directory: {OUTPUT_DIR}")
