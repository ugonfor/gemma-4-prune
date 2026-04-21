"""Push the pruned model folder to ugonfor/gemma-4-E2B-it-en (public)."""

import sys
from pathlib import Path

from huggingface_hub import HfApi

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

REPO_ID = "ugonfor/gemma-4-E2B-it-en"
FOLDER  = Path("./gemma-4-E2B-it-en").resolve()

api = HfApi()
api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)
print(f"[push] uploading {FOLDER} -> {REPO_ID}")
url = api.upload_folder(
    folder_path=str(FOLDER),
    repo_id=REPO_ID,
    repo_type="model",
    commit_message="Initial upload: English-only vocabulary prune of google/gemma-4-E2B-it",
    ignore_patterns=["*.pyc", "__pycache__/*"],
)
print(f"[done] {url}")
print(f"        https://huggingface.co/{REPO_ID}")
