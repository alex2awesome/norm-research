#!/usr/bin/env python3
"""sk3: fetch the open (ungated) checkpoints of the pre-/post-training comparison into the user's own HF cache (2026-11-18).

Anonymous download (no token), weights + tokenizer + config only. A repo that already has a complete snapshot in the shared cache
or the user's cache is left alone. Stops before a download that would leave less than 1 TB free on the cache disk.
  python3 ptx_download.py [wave1|wave2|gemma4|gated|<repo id> ...]    -> PTX_OK <repo> <path> | PTX_FAILED <repo> ...; PTX_DOWNLOAD_DONE at the end

2026-11-18 (a Hugging Face token with the licences accepted is available): the licence-gated repos of GATED are fetched with the
token in the environment variable PTX_HF_TOKEN, which is read once and removed from the environment; it is never written to disk here and
never used for an ungated repo. Checked from the laptop the same day: the token can read every repo of GATED (licences already accepted);
the Gemma 4 repos are NOT gated (Apache 2.0), so they stay anonymous. Launch without putting the token on a command line:
  ssh sk3 'read -r T; cd <dir>; PTX_HF_TOKEN="$T" nohup python3 ptx_download.py gated > ptx_download_gated.log 2>&1 &' < ~/.cache/huggingface/token
"""
import os, shutil, sys
TOKEN = (os.environ.pop("PTX_HF_TOKEN", "") or "").strip() or None
os.environ.pop("HF_HUB_OFFLINE", None); os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"): os.environ.pop(k, None)
SHARED = os.environ.get("HF_SHARED", "/lfs/skampere3/0/shared_hf_cache"); OWN = os.path.join(os.environ.get("HF_HOME", "/lfs/skampere3/0/shared_hf_cache"), "hub")
WAVE1 = ["Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-14B", "Qwen/Qwen2.5-32B",                                 # pretrained partners of the Qwen 2.5 Instruct ladder
         "allenai/Olmo-3-1025-7B", "allenai/Olmo-3-7B-Instruct-SFT", "allenai/Olmo-3-7B-Instruct-DPO", "allenai/Olmo-3-7B-Instruct",   # OLMo 3 7B: base -> SFT -> DPO -> RL
         "allenai/Olmo-3-7B-Think-SFT", "allenai/Olmo-3-7B-Think-DPO", "allenai/Olmo-3-7B-Think",
         "allenai/Olmo-3-7B-RL-Zero-Math", "allenai/Olmo-3-7B-RL-Zero-Code", "allenai/Olmo-3-7B-RL-Zero-IF", "allenai/Olmo-3-7B-RL-Zero-General", "allenai/Olmo-3-7B-RL-Zero-Mix",  # RL from the base model
         "allenai/Llama-3.1-Tulu-3-8B-SFT", "allenai/Llama-3.1-Tulu-3-8B-DPO", "allenai/Llama-3.1-Tulu-3-8B",                # Llama-3.1-8B base -> SFT -> DPO -> RLVR
         "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-14B-Base"]
WAVE2 = ["Qwen/Qwen2.5-72B", "allenai/Olmo-3-1125-32B", "allenai/Olmo-3.1-32B-Instruct-SFT", "allenai/Olmo-3.1-32B-Instruct-DPO", "allenai/Olmo-3.1-32B-Instruct",
         "allenai/Olmo-3-32B-Think-SFT", "allenai/Olmo-3-32B-Think-DPO", "allenai/Olmo-3-32B-Think",
         "allenai/Llama-3.1-Tulu-3-70B-SFT", "allenai/Llama-3.1-Tulu-3-70B-DPO", "allenai/Llama-3.1-Tulu-3-70B"]
# Gemma 4 (ungated): the repo without a suffix has no chat template (read as the pretrained checkpoint; confirm on the card), "-it" is instruction-tuned;
# "-it-assistant" repos are small draft models for speculative decoding and are not used. gemma-4-31B-it is already on sk3 (the criteria judge).
GEMMA4 = ["google/gemma-4-E2B", "google/gemma-4-E2B-it", "google/gemma-4-E4B", "google/gemma-4-E4B-it", "google/gemma-4-12B", "google/gemma-4-12B-it",
          "google/gemma-4-26B-A4B", "google/gemma-4-26B-A4B-it", "google/gemma-4-31B"]
# licence-gated: pretrained partners of the Llama 3.2 and Gemma 3 instruction-tuned models of the size ladder (their partners are on sk3, except gemma-3-1b-it)
GATED = ["meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-3B", "google/gemma-3-1b-pt", "google/gemma-3-1b-it", "google/gemma-3-4b-pt", "google/gemma-3-27b-pt"]
args = sys.argv[1:] or ["wave1"]; repos = []
for a in args: repos += WAVE1 if a == "wave1" else WAVE2 if a == "wave2" else GEMMA4 if a == "gemma4" else GATED if a == "gated" else [a]


def complete(c, name):
    d = f"{c}/{name}/snapshots"
    if not os.path.isdir(d) or not os.listdir(d): return None
    s = f"{d}/{sorted(os.listdir(d))[-1]}"; f = os.listdir(s)
    if "config.json" not in f or not any(x in f for x in ("tokenizer.json", "tokenizer.model", "vocab.json")): return None
    sh = [x for x in f if x.endswith(".safetensors")]
    if not sh: return None
    import re
    m = re.match(r"model-\d+-of-(\d+)\.safetensors", sorted(sh)[0])
    if m and len([x for x in sh if x.startswith("model-")]) != int(m.group(1)): return None
    if any(not os.path.exists(os.path.realpath(f"{s}/{x}")) for x in sh): return None
    return s


bad = 0
for repo in repos:
    name = "models--" + repo.replace("/", "--"); have = next((p for p in (complete(c, name) for c in (SHARED, OWN)) if p), None)
    if have: print(f"PTX_OK {repo} {have} (already on disk)", flush=True); continue
    os.makedirs(OWN, exist_ok=True); free = shutil.disk_usage(OWN).free / 1e12
    if free < 1.0: print(f"PTX_FAILED {repo}: {free:.2f} TB free on the cache disk, stopping", flush=True); bad += 1; break
    if repo in GATED and not TOKEN: print(f"PTX_FAILED {repo}: licence-gated, needs PTX_HF_TOKEN", flush=True); bad += 1; continue
    try:
        from huggingface_hub import snapshot_download
        p = snapshot_download(repo_id=repo, cache_dir=OWN, token=TOKEN if repo in GATED else False, max_workers=8, allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model", "*.jinja", "LICENSE*", "README*"])
        print(f"PTX_OK {repo} {p} (downloaded)" if complete(OWN, name) else f"PTX_FAILED {repo}: snapshot incomplete at {p}", flush=True)
    except Exception as e:
        print(f"PTX_FAILED {repo}: {type(e).__name__}: {str(e)[:180]}", flush=True); bad += 1
print("PTX_DOWNLOAD_DONE" if not bad else f"PTX_DOWNLOAD_PARTIAL {bad} failed", flush=True)
