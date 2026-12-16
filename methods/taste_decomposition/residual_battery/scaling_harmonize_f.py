#!/usr/bin/env python3
"""T0-protocol F-only pass for pilots, isolated from every original artifact."""
import argparse
import json
import time
import numpy as np
from sklearn.metrics import roc_auc_score

import scaling_builders as B
import scaling_contract as C
import scaling_readout as D
from scaling_holistic import apply_document_view
from scaling_rescore import CheckedScorer


def directory(cell):
    return C.OUT/"scaling/harmonized_F"/cell


def prepare(cell):
    if cell not in B.PILOT_BUILDERS:raise ValueError("Only the four legacy pilots need harmonization")
    b=B.build(cell);raw_docs=dict(b["holistic"]["docs"])
    b=apply_document_view(b);b["_raw_holistic_docs"]=raw_docs;out=directory(cell)
    _,f,manifest=C.validate_builder(cell,out)
    return b,f,out,manifest


def readout(cell):
    b,f,out,manifest=prepare(cell)
    gate=C.reproduction_gate(cell,C.OUT/cell,b,f)
    record,_=C.load_leg(C.OUT/cell,"record",b["blocks"],f["ids"])
    sampled,_=C.load_leg(C.OUT/cell,"sampled",b["blocks"],f["ids"])
    z=np.load(out/"holistic.npz",allow_pickle=False)
    assert list(z["ids"])==list(f["ids"])
    assert str(z["manifest_sha256"].item())==manifest["sha256"]
    h=np.column_stack([z["p_yes"],z["score010_mean"]])
    rec=D.fit(f,record);fused=D.fit(f,record,h);combined=D.fit(f,sampled,h)
    result=dict(cell=cell,complete=True,protocol="frozen_T0_masked",C0_reproduction=gate,
                manifest_sha256=manifest["sha256"],F={},combined_C1_F=D.public(combined),
                closure_vs_record=D.contrast(f,rec,combined,2000))
    result["raw_holistic_AUC"]={}
    for key in ("p_yes","score010_mean"):
        good=np.isfinite(z[key]);yy=f["y"][good]
        result["raw_holistic_AUC"][key]=float(roc_auc_score(yy,z[key][good])) if len(set(yy))==2 else None
    for name in rec:
        gain=fused[name]["VA_nl"]-rec[name]["VA_nl"]
        result["F"][name]=dict(gain=gain,VA_nl_record=rec[name]["VA_nl"],VA_plus_F=fused[name]["VA_nl"],
            VAT_plus_F=fused[name]["VAT_nl"],share_F=gain/rec[name]["gap"] if rec[name]["gap"]>0 else None,
            boot_gain=D.P.gboot(f["y"],fused[name]["_c"],rec[name]["_c"],f["groups"],n_boot=2000),
            residual_share=combined[name]["gap"]/rec[name]["gap"] if rec[name]["gap"]>0 else None)
    np.savez_compressed(out/"readout_oof.npz",ids=f["ids"],y=f["y"],groups=f["groups"],
                        fused_VA=fused["ledger"]["_c"],combined_VA=combined["ledger"]["_c"],combined_VAT=combined["ledger"]["_d"])
    from scaling_cpu import localization
    hb=dict(b);hb["holistic"]=dict(b["holistic"],docs=b["_raw_holistic_docs"])
    localization(cell,hb,f,rec["ledger"]["_c"],rec["ledger"]["_d"],"pilot C0 reproduced bank, seed-0 grouped OOF; harmonized F available")
    C.atomic_json(D.RESULTS/f"harmonized_f_{cell}.json",result)
    print("HARMONIZED_F_READOUT_DONE",cell,flush=True)


def score(a):
    b,f,out,manifest=prepare(a.cell)
    # Original C0 and anchors must pass; no record/cache is copied or invented.
    C.reproduction_gate(a.cell,C.OUT/a.cell,b,f)
    from vllm import LLM
    llm=LLM(model=B.R.GEMMA4,dtype="bfloat16",gpu_memory_utilization=a.gpu_mem,
            max_model_len=4096,enable_prefix_caching=True,trust_remote_code=True,
            max_num_seqs=48,max_num_batched_tokens=8192,limit_mm_per_prompt={"image":0,"audio":0})
    sc=CheckedScorer(out,llm,a);sc.gate_checked=True
    q=b["holistic"]["question"];docs=b["holistic"]["docs"];rk=b.get("row_key","id")
    yn=[f"{q}\n\n{docs[row[rk]]}\n\nAnswer Yes or No." for row in b["rows"]]
    py=sc.p_yes("holistic__yesno",yn)
    q10=q.replace("Will the following","On a scale from 0 to 10, how likely is it that the following")
    prompts=[f"{q10}\n\n{docs[row[rk]]}\n\nAnswer with EXACTLY ONE token: an integer from 0 (certainly not) to 10 (certainly). Output only the token." for row in b["rows"]]
    parser=B.R._mod(B.CLOSURE/"jokes_community/score_gemma_maps.py","harmonized_f_parser",[B.CLOSURE/"jokes_community"]).parse_tok
    s10=sc.sampled("holistic__score010",prompts,parser)
    temporary=out/"holistic.npz.tmp"
    with temporary.open("wb") as fh:
        np.savez_compressed(fh,ids=f["ids"].astype(str),y=f["y"],groups=f["groups"].astype(str),
                            p_yes=py[:,0],yes_no_mass=py[:,1],score010=s10,score010_mean=np.nanmean(s10,axis=1),
                            manifest_sha256=manifest["sha256"],question=q,judge=B.R.GEMMA4)
    temporary.replace(out/"holistic.npz")
    print("HARMONIZED_F_SCORED",a.cell,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cell",required=True);p.add_argument("--dry-run",action="store_true")
    p.add_argument("--readout",action="store_true");p.add_argument("--gpu-mem",type=float,default=.48)
    p.add_argument("--chunk",type=int,default=12000);a=p.parse_args()
    if a.dry_run:
        _,_,_,manifest=prepare(a.cell);print("HARMONIZED_F_PREFLIGHT_DONE",a.cell,manifest["sha256"],flush=True)
    elif a.readout:readout(a.cell)
    else:score(a)
