#!/usr/bin/env python3
"""ROB-1b — multi-family A-side judge sweep (extends ROB-1).

Same design as rob1_judge_swap.py: rescore the mathse_bounty + so_bounty
A-banks with a different judge, everything else imported frozen from
score_bounty_banks. Judge is parameterized by env:

  JUDGE_DIR   models--org--name dir under the shared cache (required)
  JUDGE_TAG   short tag for output dirs, e.g. llama31_8b (required)
  BLOCK32=1   pass block_size=32 to vLLM (gemma-2 FlashInfer head-256 fix)

Outputs -> outputs/rob1_<JUDGE_TAG>_banks_<cell>/. CLI identical to the
frozen scorer (--tasks/--smoke/--util/--max-model-len/--battery).
"""
import glob
import os
import sys
from pathlib import Path

CACHE = "/lfs/skampere3/0/shared_hf_cache"
jdir = os.environ["JUDGE_DIR"]
tag = os.environ["JUDGE_TAG"]
snaps = sorted(glob.glob(f"{CACHE}/{jdir}/snapshots/*/"))
assert snaps, f"no snapshot under {CACHE}/{jdir}"
os.environ["GEMMA4_PATH"] = snaps[-1]  # must precede framework import

_extra_kw = {}
if os.environ.get("BLOCK32"):
    _extra_kw["block_size"] = 32
if os.environ.get("TOKMODE"):
    _extra_kw["tokenizer_mode"] = os.environ["TOKMODE"]
if os.environ.get("EAGER"):
    _extra_kw["enforce_eager"] = True
if _extra_kw:
    import vllm
    _Orig = vllm.LLM

    class _LLMx(_Orig):
        def __init__(self, *a, **kw):
            for k, v in _extra_kw.items():
                kw.setdefault(k, v)
            super().__init__(*a, **kw)

    vllm.LLM = _LLMx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_bounty_banks as B  # noqa: E402

B.OUTS = {
    "mathse_bounty": B.REPO / f"outputs/rob1_{tag}_banks_mathse_bounty",
    "so_bounty": B.REPO / f"outputs/rob1_{tag}_banks_so_bounty",
}

# ROB-1c: per-judge template override — SYS_JSON points at a rob1c_tplsel_<tag>.json;
# each cell's builder output gets its winner_text swapped in for the house sys.
if os.environ.get("SYS_JSON"):
    import json
    _sel = json.loads(Path(os.environ["SYS_JSON"]).read_text())

    def _wrap(name, fn):
        def inner():
            b = fn()
            b["sys"] = _sel["cells"][name]["winner_text"]
            print(f"[rob1b] {name}: sys overridden by "
                  f"{_sel['cells'][name]['winner']}", flush=True)
            return b
        return inner

    B.BUILDERS = {n: _wrap(n, f) for n, f in B.BUILDERS.items()}

if __name__ == "__main__":
    print(f"[rob1b] judge={tag} path={snaps[-1]}", flush=True)
    B.main()
