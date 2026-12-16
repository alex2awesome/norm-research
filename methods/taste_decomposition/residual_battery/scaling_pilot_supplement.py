#!/usr/bin/env python3
"""Combined C1+F and H for completed pilots; never overwrites owned readouts."""
import argparse
import json
import numpy as np

import scaling_builders as B
import scaling_contract as C
import scaling_readout as D
from scaling_cpu import localization


def run(cell):
    owned=json.loads((D.RESULTS/f"readout_{cell}.json").read_text())
    assert all(k in owned for k in ("C1","E","F")), "Owner's C/E/F readout is not complete"
    b=B.build(cell);f=C.frame(cell,b);out=C.OUT/cell
    gate=C.reproduction_gate(cell,out,b,f)
    record,_=C.load_leg(out,"record",b["blocks"],f["ids"])
    sampled,extra=C.load_leg(out,"sampled",b["blocks"],f["ids"])
    z=np.load(out/"holistic.npz",allow_pickle=True)
    assert list(z["ids"].astype(str))==list(f["ids"])
    h=np.column_stack([z["p_yes"],z["score010_mean"]])
    rec=D.fit(f,record);fused=D.fit(f,record,h);combined=D.fit(f,sampled,h)
    result=dict(cell=cell,complete=True,C0_reproduction=gate,
                protocol="legacy pilot F: raw document, unmasked top-20 mass; distinct from new scaling F",
                C2_eligible=bool(cell in D.LONG_CELLS and owned["C1"]["ledger"]["delta_record_minus_sampled"]>.01),
                combined_C1_F=D.public(combined),closure_vs_record=D.contrast(f,rec,combined,2000))
    result["F"]={name:dict(gain=fused[name]["VA_nl"]-rec[name]["VA_nl"],
                            VA_nl_record=rec[name]["VA_nl"],VA_plus_F=fused[name]["VA_nl"],VAT_plus_F=fused[name]["VAT_nl"],
                            boot_gain=D.P.gboot(f["y"],fused[name]["_c"],rec[name]["_c"],f["groups"],n_boot=2000),
                            share_F=(fused[name]["VA_nl"]-rec[name]["VA_nl"])/rec[name]["gap"] if rec[name]["gap"]>0 else None,
                            residual_share=combined[name]["gap"]/rec[name]["gap"] if rec[name]["gap"]>0 else None)
                 for name in rec}
    predictions={}
    for frame in rec:
        for arm,values in (("record",rec),("fused",fused),("combined",combined)):
            for suffix,key in (("VA","_c"),("VAT","_d")):
                predictions[f"{frame}_{arm}_{suffix}"]=values[frame][key]
    np.savez_compressed(out/"pilot_supplement_oof.npz",ids=f["ids"],y=f["y"],groups=f["groups"],**predictions)
    result["E_supplement"]=D.reliability(f,b,out,sampled,extra,record,2000,fit_curve=False)
    result["E_supplement"].pop("disattenuation",None)
    result["E_protocol_note"]="Existing pilot paraphrases used temperature .9 and legacy gates. This CPU supplement adds E1 and the classical correlation diagnostic, and excludes missing-paraphrase fallbacks from ICC. Original owned E readouts remain unchanged."
    localization(cell,b,f,rec["ledger"]["_c"],rec["ledger"]["_d"],"pilot C0 reproduced bank, seed-0 grouped OOF")
    C.atomic_json(D.RESULTS/f"supplement_{cell}.json",result)
    print("PILOT_SUPPLEMENT_DONE",cell,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cell",required=True);a=p.parse_args();run(a.cell)
