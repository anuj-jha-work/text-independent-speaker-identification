
from huggingface_hub import HfApi

api = HfApi()
repo_id = "ProgramComputer/voxceleb"

info = api.dataset_info(repo_id)

print("Repository:", info.id)
print("Revision:", info.sha)
print("Total listed files:", len(info.siblings))

print("\nVoxCeleb1 files:")
for item in info.siblings:
    if "vox1" in item.rfilename.lower():
        print(item.rfilename)