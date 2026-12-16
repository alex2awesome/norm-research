#!/usr/bin/env python3
"""C/E/F readouts for the scaled battery, retaining the frozen fitting functions.

Contrasts are inside one E frame. Seed-mean AUC differences are the primary points;
paired bootstrap intervals use the frozen stack's seed-0 OOF predictions, explicitly
labelled. Tier-2 frames never acquire a fictitious F2 result. Combined C1+F is fitted
directly; overlapping recoveries are not added.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import scaling_builders as B
import scaling_contract as C
import readout_battery as P
from scaling_fit_feasibility import limitation

RESULTS = B.TD / "results/residual_battery"
LONG_CELLS = {"cw_community", "peer_verdict", "peer_revealed", "peer_curation",
              "nc_responded", "nc_outcome", "nc_agree", "press_verdict", "code_v3"}


def bank_matrix(f, A):
    pieces = [f["V"], A]
    if f.get("a_indicators"):
        assert A.shape[1] == f["a_indicators"]
        pieces.append(np.isfinite(A).astype(float))
    return np.column_stack(pieces)


def fit(f, A, extra=None):
    bank = bank_matrix(f, A)
    frames = {"ledger": bank}
    if f["tier"] == 1 and f["nuis"].shape[1]:
        frames["F2"] = np.column_stack([bank, f["nuis"]])
    result = {}
    for name, matrix in frames.items():
        if extra is not None:
            matrix = np.column_stack([matrix, extra])
        r = P.fit_arm(f["family"], matrix, f["dense"], f["y"], f["groups"])
        result[name] = dict(VA_nl=r["VA_nl_mean"], VAT_nl=r["VAT_nl_mean"],
                            gap=r["VAT_nl_mean"]-r["VA_nl_mean"],
                            VA_nl_seeds=r["VA_nl_seeds"], VAT_nl_seeds=r["VAT_nl_seeds"],
                            _c=r["_oof_VA_nl0"], _d=r["_oof_VAT_nl0"])
    return result


def public(arms):
    return {frame: {k: v for k, v in values.items() if not k.startswith("_")} for frame, values in arms.items()}


def contrast(f, record, improved, n_boot):
    result = {}
    for name in record:
        a, b = record[name], improved[name]
        delta = a["gap"] - b["gap"]
        result[name] = dict(gap_record=a["gap"], gap_improved=b["gap"],
                            delta_record_minus_improved=delta,
                            share_closed=delta/a["gap"] if a["gap"] > 0 else None,
                            eligible_cross_task=a["gap"] >= .02,
                            boot_dd=P.gboot_dd(f["y"], a["_d"], a["_c"], b["_d"], b["_c"], f["groups"], n_boot))
    return result


def summarize_icc(values):
    values = np.array(values, dtype=float)
    good = values[np.isfinite(values)]
    if not len(good):
        return dict(median=None, n_defined=0, n_total=len(values),per_criterion=values.tolist())
    return dict(median=float(np.median(good)), q25=float(np.percentile(good,25)),
                q75=float(np.percentile(good,75)), frac_below_point5=float(np.mean(good<.5)),
                n_defined=len(good), n_total=len(values), per_criterion=values.tolist())


def reliability(f, b, out, sampled, extra, record, n_boot,fit_curve=True):
    result = {}
    if "samples" in extra:
        samples = extra["samples"]
        result["E1_seed_icc"] = summarize_icc([P.icc1(samples[:, j, :]) for j in range(samples.shape[1])])
        result["E1_seed_icc"]["n_draws"] = 8
    result["within_item_sd"] = float(np.nanmean(extra["X_sd"]))
    spec=json.loads((out / "subsample.json").read_text());sub=spec["ids"]
    from scaling_subsample_alignment import subsample_positions
    si=subsample_positions(f["ids"],f["y"],sub,spec["seed"],B.R.SUBSAMPLE)
    mats = [sampled[si]]
    para, frames = [], []
    for leg in ("para1", "para2", "para3", "frame_critfirst", "frame_neutral"):
        x, _ = C.load_leg(out, leg, b["blocks"], sub)
        if leg.startswith("para"):
            # A missing paraphrase was filled by the original in the pilot runner.
            # It is not an independent readout and must never inflate reliability.
            start = 0
            for block in b["blocks"]:
                z = np.load(out / f"{leg}__{block['tag']}.npz", allow_pickle=True)
                if "y" in z:assert np.array_equal(z["y"],f["y"][si]), "Subsample labels differ after positional alignment"
                if "groups" in z:assert np.array_equal(z["groups"].astype(str),f["groups"][si]), "Subsample groups differ after positional alignment"
                missing = set(z["missing_para"].astype(str)) if "missing_para" in z else set()
                for j, criterion in enumerate(block["crits"]):
                    if criterion["id"] in missing:
                        x[:, start+j] = np.nan
                start += len(block["crits"])
            para.append(x)
        else:
            frames.append(x)
        mats.append(x)
    for key, group in (("E2_paraphrase_icc", para), ("E3_frame_icc", frames)):
        arr = [P.icc1(np.column_stack([sampled[si, j]] + [m[:, j] for m in group])) for j in range(sampled.shape[1])]
        result[key] = summarize_icc(arr)
    all_ic = summarize_icc([P.icc1(np.column_stack([m[:,j] for m in mats])) for j in range(sampled.shape[1])])
    result["E_all_readouts_icc"] = all_ic
    correlations=[]
    for j,rho_j in enumerate(all_ic["per_criterion"]):
        good=np.isfinite(sampled[si,j]);xx=sampled[si,j][good];yy=f["y"][si][good]
        r=float(np.corrcoef(xx,yy)[0,1]) if len(xx)>=10 and np.std(xx)>0 and np.std(yy)>0 else None
        corrected=r/np.sqrt(rho_j) if r is not None and np.isfinite(rho_j) and rho_j>0 else None
        correlations.append(dict(n=int(good.sum()),pearson=r,reliability=rho_j,disattenuated=corrected))
    result["classical_correlation_check"]=dict(per_criterion=correlations,
       note="Secondary classical diagnostic: Pearson(C1 expected score, label) divided by sqrt(ICC across the six readouts), on the fixed subsample. Undefined/nonpositive reliability stays missing. Values are not clipped; this is not an AUC ceiling and assumes independent measurement error.")
    rho = all_ic["median"]
    result["spearman_brown"] = ({str(k):k*rho/(1+(k-1)*rho) for k in (1,2,3,4,6,8)} if rho is not None and rho>=0 else None)
    if not fit_curve:
        result["disattenuation"]={"status":"not estimable", "reason":limitation(f)}
        return result
    # Frozen pilot averaging curve, explicitly diagnostic. Average available
    # valid readouts; missing paraphrases never become duplicate originals.
    sf = dict(f)
    for key in ("ids","uids","y","groups","dense","V","A","nuis"):
        sf[key] = f[key][si]
    reason=limitation(sf)
    if reason:
        result["disattenuation"]=dict(status="subsample curve not estimable",reason=reason,n_sub=len(si))
        return result
    rng = np.random.default_rng(7)
    curve = {}
    for k in range(1,7):
        values = []
        for _ in range(1 if k in (1,6) else 3):
            pick = [0] if k==1 else rng.choice(6,size=k,replace=False)
            x = np.nanmean(np.stack([mats[i] for i in pick]),axis=0)
            rr=P.fit_arm(sf["family"],bank_matrix(sf,x),sf["dense"],sf["y"],sf["groups"])
            if k==6:six_rr=rr
            values.append((rr["VA_nl_mean"],rr["VAT_nl_mean"]))
        curve[str(k)] = dict(VA_nl=float(np.mean([v[0] for v in values])),VAT_nl=float(np.mean([v[1] for v in values])))
    va = np.array([curve[str(k)]["VA_nl"] for k in range(1,7)])
    coef = np.linalg.lstsq(np.column_stack([np.ones(6),-1/np.arange(1,7)]),va,rcond=None)[0]
    rr=P.fit_arm(sf["family"],bank_matrix(sf,record[si]),sf["dense"],sf["y"],sf["groups"])
    result["disattenuation"] = dict(n_sub=len(si),curve_VA_nl_by_k=curve,
                                    empirical_gap_averaged=six_rr["VAT_nl_mean"]-six_rr["VA_nl_mean"],
                                    empirical_gap_reduction=(rr["VAT_nl_mean"]-rr["VA_nl_mean"])-(six_rr["VAT_nl_mean"]-six_rr["VA_nl_mean"]),
                                    empirical_boot_dd=P.gboot_dd(sf["y"],rr["_oof_VAT_nl0"],rr["_oof_VA_nl0"],six_rr["_oof_VAT_nl0"],six_rr["_oof_VA_nl0"],sf["groups"],n_boot),
                                    VA_inf_extrapolated_DIAGNOSTIC_ONLY=float(coef[0]),
                                    curve_monotone_increasing=bool(np.all(np.diff(va)>=-.005)),
                                    gap_record_sub=rr["VAT_nl_mean"]-rr["VA_nl_mean"],
                                    gap_inf_DIAGNOSTIC_ONLY=rr["VAT_nl_mean"]-float(coef[0]),
                                    note="Paraphrase/frame changes and small grouped samples invalidate interpreting an AUC extrapolation as a measured noise ceiling.")
    return result


def run(cell, n_boot=2000, stage="full"):
    start=time.time(); b=B.build(cell); f=C.frame(cell,b); out=C.OUT/cell
    gate=C.reproduction_gate(cell,out,b,f)
    record,_=C.load_leg(out,"record",b["blocks"],f["ids"])
    sampled,extra=C.load_leg(out,"sampled",b["blocks"],f["ids"])
    result=dict(cell=cell,tier=f["tier"],n_E=len(f["y"]),n_groups=len(set(f["groups"])),K=sampled.shape[1],
                family=f["family"],C0_reproduction=gate,T_E=float(roc_auc_score(f["y"],f["dense"])),
                metadata=f["metadata"],complete=False,
                bootstrap_note="2,000 group-paired draws on seed-0 OOF scores; primary points are mean AUC over frozen seeds 0,1,2.")
    reason=limitation(f)
    if reason:
        hp=np.load(out/"holistic.npz",allow_pickle=True)
        assert list(hp["ids"].astype(str))==list(f["ids"])
        result.update(primary_readout_available=False,primary_readout_limitation=reason,C2_eligible=False,
                      F={"raw_holistic_AUC":{},"fused_readout":"not estimable under the frozen recipe"})
        for key in ("p_yes","score010_mean"):
            good=np.isfinite(hp[key]);yy=f["y"][good]
            result["F"]["raw_holistic_AUC"][key]=float(roc_auc_score(yy,hp[key][good])) if len(set(yy))==2 else None
        result["E"]=reliability(f,b,out,sampled,extra,record,n_boot,fit_curve=False)
        result.update(complete=True,stage="scoring_complete_primary_readout_not_estimable",runtime_sec=time.time()-start)
        C.atomic_json(RESULTS/f"readout_{cell}.json",result)
        print("SCALING_READOUT_NOT_ESTIMABLE",cell,reason,flush=True)
        return result
    result["primary_readout_available"]=True
    rec=fit(f,record); smp=fit(f,sampled)
    result["rungs"]={"C0_record":public(rec),"C1_sampled":public(smp)}
    result["C1"]=contrast(f,rec,smp,n_boot)
    for values in result["C1"].values():
        values["gap_sampled"]=values["gap_improved"]
    hp=np.load(out/"holistic.npz",allow_pickle=True)
    assert list(hp["ids"].astype(str))==list(f["ids"])
    py,s10=hp["p_yes"].astype(float),hp["score010_mean"].astype(float)
    h=np.column_stack([py,s10])
    fused=fit(f,record,h); combined=fit(f,sampled,h)
    def auc_missing(x):
        good=np.isfinite(x)
        return float(roc_auc_score(f["y"][good],x[good])) if len(set(f["y"][good]))==2 else None
    result["F"] = dict(auc_p_yes=auc_missing(py),auc_score010=auc_missing(s10),
                        p_yes_na_rate=float(np.isnan(py).mean()),score010_na_rate=float(np.isnan(s10).mean()),frames={})
    for name in rec:
        a,fu,co=rec[name],fused[name],combined[name]
        gain=fu["VA_nl"]-a["VA_nl"]
        result["F"]["frames"][name]=dict(VA_nl_record=a["VA_nl"],full_model_T=result["T_E"],
          VA_plus_holistic_nl=fu["VA_nl"],VA_plus_holistic_plus_T_nl=fu["VAT_nl"],
          gain_VA_plus_F=gain,share_F=gain/a["gap"] if a["gap"]>0 else None,
          boot_gain=P.gboot(f["y"],fu["_c"],a["_c"],f["groups"],n_boot=n_boot),
          C1_plus_F_VA_nl=co["VA_nl"],C1_plus_F_VAT_nl=co["VAT_nl"],
          residual_after_C1_F=co["gap"],residual_share=co["gap"]/a["gap"] if a["gap"]>0 else None)
    result["F"].update(result["F"]["frames"]["ledger"])
    if cell in ("code_v3","chandra_cw_v2","chandra_humor_v2"):
        from scaling_context_readout import summarize
        result["within_context_sensitivity"]=summarize(f["y"],f["groups"],
            dict(record_VA=rec["ledger"]["_c"],record_VAT=rec["ledger"]["_d"],
                 sampled_VA=smp["ledger"]["_c"],sampled_VAT=smp["ledger"]["_d"],
                 fused_VA=fused["ledger"]["_c"],combined_VA=combined["ledger"]["_c"],combined_VAT=combined["ledger"]["_d"]))
    result["C2_eligible"]=bool(cell in LONG_CELLS and result["C1"]["ledger"]["delta_record_minus_improved"]>.01)
    path=RESULTS/f"readout_{cell}.json"
    result["stage"]="C1_F_complete_E_pending"; C.atomic_json(path,result)
    # Store aligned predictions for H, timing and identity readouts.
    np.savez_compressed(out/"readout_oof.npz",ids=f["ids"],uids=f["uids"],y=f["y"],groups=f["groups"],
                        dense=f["dense"],record_VA=rec["ledger"]["_c"],record_VAT=rec["ledger"]["_d"],
                        sampled_VA=smp["ledger"]["_c"],sampled_VAT=smp["ledger"]["_d"],
                        fused_VA=fused["ledger"]["_c"],combined_VA=combined["ledger"]["_c"],combined_VAT=combined["ledger"]["_d"])
    if stage=="full":
        result["E"]=reliability(f,b,out,sampled,extra,record,n_boot)
        result["complete"]=True;result["stage"]="C_E_F_complete"
    result["runtime_sec"]=time.time()-start
    C.atomic_json(path,result)
    print("SCALING_READOUT_DONE",cell,flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cell",required=True);p.add_argument("--n-boot",type=int,default=2000)
    p.add_argument("--stage",choices=("cf","full"),default="full");a=p.parse_args();run(a.cell,a.n_boot,a.stage)
