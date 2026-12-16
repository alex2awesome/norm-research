"""Pull Qwen/Qwen3-32B into sk2's RAM disk (/dev/shm) for the matched-arm server.

sk2's login profile points HF_TOKEN_PATH at an AFS file that is unreadable from non-interactive
shells, and huggingface_hub reads that path even for public models when token is None.  Patch
the constant in-process so no token file is ever read, and keep every cache path on /dev/shm
because sk2's /lfs disk is full.
"""
import os, sys, time
os.environ["HF_HOME"] = "/dev/shm/hf"
os.environ["HF_HUB_CACHE"] = "/dev/shm/hf/hub"
os.environ["HF_TOKEN_PATH"] = "/dev/shm/hf/no_token"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ.pop("HF_TOKEN", None)
import huggingface_hub.constants as C
C.HF_TOKEN_PATH = "/dev/shm/hf/no_token"
C.HF_HOME = "/dev/shm/hf"
C.HF_HUB_CACHE = "/dev/shm/hf/hub"
from huggingface_hub import snapshot_download

for attempt in range(1, 8):
    try:
        p = snapshot_download("Qwen/Qwen3-32B", cache_dir="/dev/shm/hf/hub",
                              allow_patterns=["*.safetensors", "*.json", "*.txt"], max_workers=8, token=False)
        print("SNAPSHOT", p, flush=True)
        sys.exit(0)
    except Exception as e:
        print(f"attempt {attempt} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
        time.sleep(30)
sys.exit(1)
