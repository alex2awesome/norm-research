#!/usr/bin/env python3
"""Upload the staged judge package to Hugging Face as ONE commit (model repository, created private if it does not exist).
The token is read from the environment (HF_TOKEN), never from disk:
  ssh sk3 'read -r HF_TOKEN; export HF_TOKEN; python upload_release.py --folder <staged dir>' < ~/.cache/huggingface/token
--dry lists what would be sent. The repository's visibility is never changed here."""
import argparse, os
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--folder", required=True); ap.add_argument("--repo", default="alex2awesome/CreativePreferences-judges")
ap.add_argument("--message", default="Judge package: dense adapters, heads, criteria, pipeline"); ap.add_argument("--dry", action="store_true")
a = ap.parse_args(); root = Path(a.folder); files = sorted(p for p in root.rglob("*") if p.is_file())
size = sum(p.stat().st_size for p in files); print(f"{len(files)} files, {size / 2 ** 30:.2f} GiB under {root}")
bad = [str(p.relative_to(root)) for p in files if p.name in ("refs.jsonl", "refs_dense.json") or "/refs/" in str(p) or p.suffix in (".log", ".pyc")]
assert not bad, f"files that must not be published: {bad[:5]}"
if a.dry:
    for p in files[:40]:
        print(" ", p.relative_to(root), p.stat().st_size)
    raise SystemExit
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(a.repo, repo_type="model", private=True, exist_ok=True)
info = api.upload_folder(folder_path=str(root), repo_id=a.repo, repo_type="model", commit_message=a.message, ignore_patterns=["**/__pycache__/**", "*.pyc"])
m = api.model_info(a.repo, files_metadata=True)
print("UPLOAD_OK", info.commit_url if hasattr(info, "commit_url") else info, "| private:", m.private, "| files on the hub:", len(m.siblings),
      "| bytes on the hub:", sum((s.size or 0) for s in m.siblings), "| local bytes:", size)
