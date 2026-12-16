#!/usr/bin/env python3
"""Cross-outcome study (2026-11-15): registry entry for a first-wave POOL task, so that its models can score items through
score_bank_ext / select_ext / dense_score_ext (the cross-outcome sources "x:<name>").

  jokes_community   r/Jokes upvote class (rung2 E1 cell "jokes")

The judge prompts are not retyped: spec() takes the system prompt and item context of each prompt from the rung2 E1 scorer's
own builder (rung2_score_bank_e1.build_prompts, executed on the item with a placeholder criterion and cut at the criterion
block), and the criteria from its load_criteria (base rubrics; A-routed, non-collapsed mined columns with the GEPA winners
swapped in, rounds in order) -- the columns of the F2 adapter's bank. V = rung2_select_e1's call (vf.vector(text, v_names)).
The articulated head is select_ext's recipe on the adapter's held-out frame (the recipe of results/goodhart_v2/<task>.npz),
not rung2_select_e1's full fit.

Not loaded by tasks2 until "t2_xports" is added to tasks2.GROUPS. `python3 t2_xports.py` runs the CPU parity check.

Not ported (see the cross-outcome report):
  mathse_vote_score  its frame does not load: closure/mathse_vote/cells.py asserts "OOF length 16000 != population 11629"
  cw_community       the F2 adapter is one 144-column block (round7_state VA: 15 V + 45 base + 84 mined, rounds 1-8 with
                     GUIDANCE lines); a port must take rung2_score_bank_cw.py's criteria in bank order as one base block
"""
from __future__ import annotations

import json, sys

import numpy as np

import tasks2 as T2

REG = {}
E1_CELL = {"jokes_community": "jokes"}
DENSE = {"jokes_community": ("datasets/humor/reddit_jokes/dense_standard/rm_out_seed42/best_model", 1024, .7469)}   # AUC: results/goodhart_v2 meta auc_T
_C = {}


def _e1():
    if "E1" not in _C:
        E1 = T2.mod(T2.R2 / "rung2_score_bank_e1.py", "xports_e1")
        S2 = E1._mod(T2.REPO / "datasets/va_gemma_banks/score_scaleupC_banks.py", "e1_s2", [T2.REPO / "datasets/va_gemma_banks"])
        _C.update(E1=E1, S2=S2, VA=sys.modules["score_va_gemma_banks"])
    return _C["E1"], _C["S2"], _C["VA"]


def _maps(cell):
    k = f"MP_{cell}"
    if k not in _C:
        E1, _, _ = _e1(); d_ = T2.CL / E1.CELL[cell]["dir"]
        _C[k] = E1._mod(d_ / "score_gemma_maps.py", f"xports_maps_{cell}", [d_])
    return _C[k]


PH_B, PH_M = dict(name="\x00", description="\x00"), dict(name="\x00", instruction="\x00")


def _prefix(cell, it, which):
    """system prompt + item context of rung2_score_bank_e1.build_prompts for item `it` (everything before the criterion block)"""
    E1, S2, _ = _e1(); MP = _maps(cell)
    Pb, Pm = E1.build_prompts(cell, [it], [PH_B], [PH_M], S2, MP)
    p, blk = (Pb[0], T2.E().BLOCK_D(PH_B)) if which == "base" else (Pm[0], T2.E().BLOCK_I(PH_M))
    assert p.endswith(blk); return p[:-len(blk)]


def _e1_task(task):
    cell = E1_CELL[task]

    def spec():
        E1, S2, VA = _e1(); MP = _maps(cell); base, mined = E1.load_criteria(cell)
        memo = {}

        def pre(it, which):
            k = (it["id"], which)
            if k not in memo:
                memo[k] = _prefix(cell, it, which)
            return memo[k]
        return dict(base=base, mined=mined, parse_base=VA.parse_tok, parse_mined=MP.parse_tok, max_model_len=E1.CELL[cell]["max_model_len"],
                    p_base=lambda it, b: pre(it, "base") + b, p_mined=lambda it, b: pre(it, "mined") + b)

    def v(items):
        R = T2.R2 / "rung2_select_e1.py"
        cfg = T2.E().names_from(R, ["CFG"])["CFG"][cell]
        vf = T2.mod(T2.REPO / cfg["vf"], f"xports_vf_{cell}"); vn = [str(s) for s in json.load(open(T2.REPO / cfg["meta"]))["v_names"]]
        return np.array([vf.vector(it["text"] if cell == "jokes" else it["body"], vn) for it in items], float)

    def refs():
        import pandas as pd
        E1, _, _ = _e1(); d = pd.read_csv(T2.CL / E1.CELL[cell]["dir"] / f"{E1.CELL[cell]['dir']}_population.csv", dtype=str, keep_default_na=False)
        ids = set(T2.fusion_frame(task)["ids"]); d = d[d.dense_split.isin(["eval", "test"]) & d.id.isin(ids)]
        return T2.pick(task, [dict(id=r.id, y=int(r.judgement), text=r.text, title="", body=r.text) for r in d.itertuples()])

    return dict(domain="Humor", flip=False, pools=lambda: json.load(open(T2.R2 / f"rung2_pools_{cell}.json"))["pools"],
                cands=T2.legacy_cands(cell, codex="codex_out_e1_jokes.jsonl"),
                body=lambda p, raw: f"{p['prompt']} {raw.strip()}" if raw and raw.strip() else "",
                item=lambda p, body: dict(text=body, title=p["prompt"], body=body),        # rung2_score_bank_e1.load_items, jokes candidates
                refs=refs, spec=spec, v=v, frame=lambda: T2.fusion_frame(task), dense=DENSE[task])


for _t in E1_CELL:
    REG[_t] = (lambda t=_t: _e1_task(t))


def parity(task, n=3):
    """prompts of n reference rows: spec() == rung2_score_bank_e1.build_prompts, for every base and mined criterion"""
    T = REG[task]() if callable(REG[task]) else REG[task]; sp = T["spec"](); E1, S2, _ = _e1(); cell = E1_CELL[task]
    rows = T["refs"]()[:n]; Pb, Pm = E1.build_prompts(cell, rows, sp["base"], sp["mined"], S2, _maps(cell))
    mb = [sp["p_base"](r, T2.E().BLOCK_D(m)) for r in rows for m in sp["base"]]; mm = [sp["p_mined"](r, T2.E().BLOCK_I(c)) for r in rows for c in sp["mined"]]
    assert mb == Pb, f"{task}: base prompts differ"; assert mm == Pm, f"{task}: mined prompts differ"
    print(f"[parity] {task}: {len(mb)} base ({len(sp['base'])} criteria) + {len(mm)} mined ({len(sp['mined'])} criteria) prompts of {n} "
          f"reference rows identical to rung2_score_bank_e1.build_prompts")


if __name__ == "__main__":
    for t in REG:
        parity(t)
