#!/usr/bin/env python3
"""sk3: make sure the Qwen2.5-Instruct sizes of the generator size ladder are on disk (anonymous download, no token).

A size already in the shared cache or in the user's own cache is left alone. Others are downloaded into the user's own
cache ($HF_HOME/hub), weights and tokenizer files only. Refuses to start a download that would leave less than 150 GB free.
  python3 qsize_download.py [qwen3b qwen7b qwen32b qwen72b]  -> prints QSIZE_MODEL_OK <family> <path> per size, QSIZE_DOWNLOAD_DONE at the end
"""
import os, shutil, sys
os.environ.pop("HF_HUB_OFFLINE", None); os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"; os.environ.pop("HF_TOKEN", None); os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
SHARED = os.environ.get("HF_SHARED", "/lfs/skampere3/0/shared_hf_cache"); OWN = os.path.join(os.environ.get("HF_HOME", "/lfs/skampere3/0/shared_hf_cache"), "hub")
SIZES = {"qwen3b": ("3B", 8), "qwen7b": ("7B", 17), "qwen32b": ("32B", 70), "qwen72b": ("72B", 150)}      # family -> (name, GB on disk, about)
want = sys.argv[1:] or list(SIZES); bad = 0
for fam in want:
    size, gb = SIZES[fam]; name = f"models--Qwen--Qwen2.5-{size}-Instruct"
    have = next((f"{c}/{name}" for c in (SHARED, OWN) if os.path.isdir(f"{c}/{name}/snapshots") and os.listdir(f"{c}/{name}/snapshots")), None)
    if have:
        snap = sorted(os.listdir(have + "/snapshots"))[-1]; files = os.listdir(f"{have}/snapshots/{snap}")
        if any(f.endswith(".safetensors") for f in files) and "config.json" in files:
            print(f"QSIZE_MODEL_OK {fam} {have} (already on disk)", flush=True); continue
        print(f"{fam}: {have} is incomplete ({len(files)} files); downloading into the user's cache", flush=True)
    os.makedirs(OWN, exist_ok=True); free = shutil.disk_usage(OWN).free / 1e9
    if free - gb < 150:
        print(f"QSIZE_MODEL_SKIPPED {fam}: {free:.0f} GB free on the cache disk, the model needs about {gb} GB", flush=True); bad += 1; continue
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(repo_id=f"Qwen/Qwen2.5-{size}-Instruct", cache_dir=OWN, token=False, max_workers=8,
                                 allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model", "LICENSE*", "README*"])
        print(f"QSIZE_MODEL_OK {fam} {OWN}/{name} (downloaded: {path})", flush=True)
    except Exception as e:
        print(f"QSIZE_MODEL_FAILED {fam}: {type(e).__name__}: {str(e)[:200]}", flush=True); bad += 1
print("QSIZE_DOWNLOAD_DONE" if not bad else f"QSIZE_DOWNLOAD_PARTIAL {bad} size(s) missing", flush=True)
