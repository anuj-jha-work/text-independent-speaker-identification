from pathlib import Path
import pandas as pd

metadata_path = Path("data/manifests/vox1_meta.csv")
output_path = Path("data/manifests/selected_speakers.csv")

df = pd.read_csv(metadata_path, sep="\t")

# Use development speakers only
dev = df[df["Set"] == "dev"].copy()

# Deterministic selection: first 50 IDs in sorted order
selected = (
    dev.sort_values("VoxCeleb1 ID")
       .head(50)
       .reset_index(drop=True)
)

output_path.parent.mkdir(parents=True, exist_ok=True)
selected.to_csv(output_path, index=False)

print(f"Selected {len(selected)} speakers")
print(selected[["VoxCeleb1 ID", "VGGFace1 ID"]].to_string(index=False))
print(f"\nSaved to: {output_path}")