#!/usr/bin/env python3
"""CPU extensions for the scaling campaign; one cell in each process."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from scaling_fit_feasibility import limitation

import scaling_builders as B
import scaling_contract as C
import readout_battery as P
import h_gap_localization as H
import g_individual_taste as G

RESULTS=B.TD/"results/residual_battery"


def localization(cell,b,f,va,vat,baseline_kind):
    y,groups,dense=f["y"],f["groups"],f["dense"]
    adv=H.mw_contrib(y,dense)-H.mw_contrib(y,va)
    gap=float(roc_auc_score(y,dense)-roc_auc_score(y,va))
    for cls in (0,1):
        assert np.isclose(adv[y==cls].mean(),gap), "Mann-Whitney decomposition does not reproduce AUC gap"
    docs=b["holistic"]["docs"]
    text=[docs[r.get(b.get("row_key","id"))] for r in b["rows"]]
    cov=dict(length_chars=np.array(list(map(len,text))),na_share_of_criteria=np.isnan(f["A"]).mean(axis=1),
             T_confidence=np.abs(dense-.5),VA_confidence=np.abs(va-.5))
    out=C.OUT/cell
    blocks=b["blocks"]
    if all((out/f"sampled__{x['tag']}.npz").exists() for x in blocks):
        _,extra=C.load_leg(out,"sampled",blocks,f["ids"])
        cov["judge_within_item_sd"]=np.nanmean(extra["X_sd"],axis=1)
    if (out/"holistic.npz").exists():
        z=np.load(out/"holistic.npz",allow_pickle=True)
        assert list(z["ids"].astype(str))==list(f["ids"])
        cov["holistic_score"]=z["score010_mean"]
    harmonized=C.OUT/"scaling/harmonized_F"/cell/"holistic.npz"
    if harmonized.exists():
        z=np.load(harmonized,allow_pickle=False)
        assert list(z["ids"])==list(f["ids"])
        cov["holistic_score_T0_view"]=z["score010_mean"]
    result=dict(cell=cell,n_E=len(y),n_groups=len(set(groups)),exploratory=True,baseline_kind=baseline_kind,
                AUC=dict(T=float(roc_auc_score(y,dense)),VA_nl=float(roc_auc_score(y,va)),VAT_nl=float(roc_auc_score(y,vat)) if vat is not None else None),
                check_mean_adv_equals_gap=dict(pos=float(adv[y==1].mean()),neg=float(adv[y==0].mean()),gap_T_minus_VA=gap),
                concentration={},correlates={},bins={})
    for cls,label in ((1,"pos"),(0,"neg")):
        vals=adv[y==cls];ordered=np.sort(vals)[::-1];total=np.maximum(vals,0).sum()
        result["concentration"][label]=dict(n=len(vals),share_items_with_positive_adv=float(np.mean(vals>0)),
            top10pct_share_of_positive_advantage=float(np.maximum(ordered[:max(1,len(vals)//10)],0).sum()/total) if total>0 else None,
            top25pct_share_of_positive_advantage=float(np.maximum(ordered[:max(1,len(vals)//4)],0).sum()/total) if total>0 else None)
    for name,x in cov.items():
        result["correlates"][name]={}
        for cls,label in ((1,"pos"),(0,"neg")):
            good=(y==cls)&np.isfinite(x)
            r,p=spearmanr(x[good],adv[good]) if good.sum()>20 and np.std(x[good])>0 else (np.nan,np.nan)
            result["correlates"][name][label]=dict(rho=float(r),p=float(p),n=int(good.sum()))
        good=np.isfinite(x)
        edges=np.unique(np.quantile(x[good],np.linspace(0,1,5))) if good.any() else []
        strata=np.digitize(x,edges[1:-1]) if len(edges)>1 else np.zeros(len(y),int)
        bins=[]
        for level in np.unique(strata[good]):
            m=good&(strata==level)
            if m.sum()>=30 and len(set(y[m]))==2:
                bins.append(dict(bin=int(level),n=int(m.sum()),gap_T_minus_VA=P.gboot(y[m],dense[m],va[m],groups[m],n_boot=2000)))
        result["bins"][name]=bins
    lines=[f"# H examples: {cell}","Exploratory extremes of the per-item AUC contribution; not representative samples.",""]
    for cls in (1,0):
        ix=np.flatnonzero(y==cls)
        for direction,order in (("T advantage",np.argsort(-adv[ix])),("VA advantage",np.argsort(adv[ix]))):
            lines.append(f"## Class {cls}: {direction}\n")
            for i in ix[order[:12]]:
                lines.append(f"- `{f['ids'][i]}`: contribution {adv[i]:+.4f}, T {dense[i]:.4f}, VA {va[i]:.4f}\n\n  "+text[i][:1200].replace("\n"," ")+"\n")
    RESULTS.mkdir(parents=True,exist_ok=True)
    C.atomic_json(RESULTS/f"h_gap_localization_{cell}.json",result)
    (RESULTS/f"h_gap_localization_{cell}_examples.md").write_text("\n".join(lines))
    return result


def identity_sources(cell,f):
    if cell=="so_accepted":
        p=B.ROOT/"outputs/residual_battery/deciders/so_askers.csv"
        with p.open() as fh:
            by={str(r["question_id"]):r["asker_user_id"] or None for r in csv.DictReader(fh)}
        return {"asker":np.array([by.get(g) for g in f["groups"]],object)}
    if cell=="code_v3":
        path=B.ROOT/"outputs/residual_battery/scaling/inputs/code_v3_authors.jsonl"
        if not path.exists():
            raise FileNotFoundError("PR-author identity join is still pending: "+str(path))
        by={r["id"]:r.get("author") for r in map(json.loads,path.read_text().splitlines())}
        return {"repository":f["groups"],"PR_author":np.array([by.get(i) for i in f["ids"]],object)}
    if cell in ("nc_responded","nc_outcome","nc_agree"):
        d=B.CLOSURE/"nc_responded"
        lib=B.R._mod(d/"nc_closure_lib.py","scale_identity_nc",[d])
        pop=lib.load_population()
        by=dict(zip(map(str,pop["doc_id"]),map(str,pop["agency"])))
        return {"agency":np.array([by.get(i) for i in f["ids"]],object)}
    return {}


def identity_extension(cell,f,n_boot=2000):
    from scaling_readout import bank_matrix
    X=bank_matrix(f,f["A"]);y,g=f["y"],f["groups"]
    results={}
    for name,identity in identity_sources(cell,f).items():
        folds=list(GroupKFold(min(5,len(set(g)))).split(X,y,g))
        outputs={name:[] for name in ("VA","VA_id","VAT","VAT_id")}
        seen=np.zeros(len(y),bool)
        for seed in (0,1,2):
            current={name:np.zeros(len(y)) for name in outputs}
            for tr,te in folds:
                count=pd.DataFrame(dict(identity=identity[tr],group=g[tr])).dropna().drop_duplicates().groupby("identity").size()
                # Training-only vocabulary, bounded by HistGB's categorical capacity.
                levels=sorted(count[count>=5].index,key=lambda k:(-count[k],str(k)))[:254]
                vocab={level:i for i,level in enumerate(levels)}
                encoded=np.array([vocab.get(k,np.nan) for k in identity],float)
                seen[te]=np.isfinite(encoded[te])
                for arm in current:
                    matrix=X
                    if arm.startswith("VAT"):
                        matrix=np.column_stack([matrix,f["dense"]])
                    cat=None
                    if arm.endswith("_id"):
                        cat=[matrix.shape[1]];matrix=np.column_stack([matrix,encoded])
                    model=HistGradientBoostingClassifier(random_state=seed,categorical_features=cat,**G.GBM)
                    model.fit(matrix[tr],y[tr]);current[arm][te]=model.predict_proba(matrix[te])[:,1]
            for arm in outputs:
                outputs[arm].append(current[arm])
        pred={arm:np.mean(v,axis=0) for arm,v in outputs.items()}
        auc={arm:float(roc_auc_score(y,p)) for arm,p in pred.items()}
        gap=auc["VAT"]-auc["VA"];gain=auc["VA_id"]-auc["VA"]
        results[name]=dict(n_E=len(y),coverage=float(np.mean([x is not None for x in identity])),
                          recurring_identity_test_coverage=float(seen.mean()),AUC=auc,
                          identified=bool(seen.any()),
                          gain=gain,share_gap_recovered=gain/gap if gap>0 else None,
                          boot_gain=P.gboot(y,pred["VA_id"],pred["VA"],g,n_boot=n_boot),
                          within_context={arm:dict(zip(("auc","n_mixed_groups"),G.within_q_auc(y,p,g))) for arm,p in pred.items()},
                          note="All arms use identical held-out E rows and grouped folds; categorical vocabulary is fitted inside each training fold. Identity splits permit criterion-by-identity interactions.")
    if cell=="code_v3":
        results["interpretation"]="PR author is the submitter, not the merge decider. Repository is a maintainer/context proxy; repository-disjoint folds leave repository identities unseen. Missing/deleted/ambiguous author mappings remain unknown."
    if results:
        C.atomic_json(RESULTS/f"g_individual_taste_{cell}.json",dict(cell=cell,extensions=results))
    return results


def main():
    p=argparse.ArgumentParser();p.add_argument("--cell",required=True);p.add_argument("--legs",default="H,G,B")
    a=p.parse_args();b=B.build(a.cell);f=C.frame(a.cell,b)
    baseline=None
    if "H" in a.legs.split(","):
        oof=C.OUT/a.cell/"readout_oof.npz"
        if oof.exists():
            z=np.load(oof,allow_pickle=True)
            assert list(z["ids"].astype(str))==list(f["ids"])
            va,vat=z["record_VA"],z["record_VAT"]
            baseline_kind="C0 reproduced bank, seed-0 grouped OOF"
        else:
            from scaling_readout import bank_matrix
            reason=limitation(f)
            if reason:
                z=np.load(B.TD/"results"/f"{a.cell}_va_oof.npz",allow_pickle=True)
                pos={str(key):i for i,key in enumerate(z["ids"])};ix=[pos[i] for i in f["ids"]]
                assert np.array_equal(z["y"][ix],f["y"])
                assert np.array_equal(z["groups"][ix].astype(str),f["groups"])
                va,vat=z["VA_nl"][ix],None
                baseline_kind="Historical full-population grouped OOF, restricted to E. E-only refit unavailable: "+reason
            else:
                rr=P.fit_arm(f["family"],bank_matrix(f,f["A"]),f["dense"],f["y"],f["groups"])
                va,vat=rr["_oof_VA_nl0"],rr["_oof_VAT_nl0"]
                baseline=rr;baseline_kind="stored frozen bank, seed-0 grouped OOF; prior to C0 rescoring"
        localization(a.cell,b,f,va,vat,baseline_kind)
    if "G" in a.legs.split(","):
        identity_extension(a.cell,f)
    if "B" in a.legs.split(","):
        from scaling_timing import run
        run(a.cell,f,baseline)
    C.atomic_json(RESULTS/f"cpu_extensions_{a.cell}.json",dict(cell=a.cell,legs=a.legs.split(","),complete=True))
    print("SCALING_CPU_DONE",a.cell,flush=True)


if __name__=="__main__":
    main()
