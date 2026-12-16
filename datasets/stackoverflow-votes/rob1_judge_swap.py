#!/usr/bin/env python3
"""ROB-1 — paper-3 judge-family robustness (A-side).

Rescores the mathse_bounty + so_bounty A-banks with Qwen2.5-14B-Instruct as the
judge, holding EVERYTHING else identical to the Gemma pass of record: rows,
banks, SYS prompts, truncation, anchors, shard logic are all IMPORTED from
score_bounty_banks (which itself imports them from the sibling scorers).  The
ONLY degree of freedom is the judge weights, injected via the framework's
GEMMA4_PATH env hook before import.  14B sits inside the 12--27B judge-ladder
saturation tier established in the companion paper, so this is a family swap at
matched effective capability, not a capability downgrade.

Outputs -> outputs/rob1_qwen14b_banks_<cell>/ ; the Gemma dirs are untouched.

Usage (same CLI as score_bounty_banks):
  python rob1_judge_swap.py --tasks mathse_bounty,so_bounty --smoke 40 --util 0.28
  python rob1_judge_swap.py --tasks mathse_bounty,so_bounty --util 0.28
"""
import os
import sys
from pathlib import Path

QWEN14B = ("/lfs/skampere3/0/shared_hf_cache/models--Qwen--Qwen2.5-14B-Instruct/"
           "snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8")
os.environ["GEMMA4_PATH"] = QWEN14B  # must precede framework import

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_bounty_banks as B  # noqa: E402

B.OUTS = {
    "mathse_bounty": B.REPO / "outputs/rob1_qwen14b_banks_mathse_bounty",
    "so_bounty": B.REPO / "outputs/rob1_qwen14b_banks_so_bounty",
}

if __name__ == "__main__":
    B.main()
