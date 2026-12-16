"""B extensions: label-blind timing columns, same E rows and frozen readout."""
import gzip
import json

import numpy as np
import pandas as pd

import scaling_builders as B
import scaling_contract as C
import readout_battery as P
import b_timing as BT


def timing(cell, f):
    if cell == "so_votes":
        path=B.ROOT/"datasets/stackoverflow-votes/va/population.csv.gz"
        pop=pd.read_csv(path,dtype={"row_id":str}).set_index("row_id").reindex(f["ids"])
        names=["position","age_days_from_q","n_answers_q","year"]
        x=pop[names].to_numpy(float)
        first=np.where(np.isfinite(x[:,0]),(x[:,0]==1).astype(float),np.nan)
        return x,names,dict(position_quintile=x[:,0],is_first=first,age_days_quintile=x[:,1],year=x[:,3]),str(path),None
    if cell == "journalism_tweets":
        path=B.ROOT/"datasets/journalism-tweets/va_v3/population.csv.gz"
        pop=pd.read_csv(path,usecols=["row_id","day"],dtype=str).set_index("row_id").reindex(f["ids"])
        dates=pd.to_datetime(pop.day,errors="coerce",utc=True)
        caveat="Day only: no within-day exposure or posting-order variable is available."
    elif cell == "rr_community":
        path=B.ROOT/"datasets/creative-writing/royalroad_community_cell/rr_community_population.jsonl.gz"
        with gzip.open(path,"rt") as fh:
            pop=pd.DataFrame(map(json.loads,fh)).set_index("row_id").reindex(f["ids"])
        dates=pd.to_datetime(pop.date_created,errors="coerce",utc=True)
        caveat="Plan's wayback_ts/chapter_rank are absent from the followers population. This extension uses date_created only; counts of chapters/views/followers are excluded as post-publication quantities. Original weak-anchor caveat remains."
    else:
        return None
    days=np.array([(d.timestamp()/86400 if pd.notna(d) else np.nan) for d in dates])
    x=np.column_stack([days,dates.dt.year,dates.dt.month,dates.dt.dayofweek]).astype(float)
    return x,["publication_day","year","month","day_of_week"],dict(era_quintile=days),str(path),caveat


def run(cell,f,baseline=None,n_boot=2000):
    t=timing(cell,f)
    if t is None:
        return {"status":"not scoped for this cell"}
    from scaling_readout import bank_matrix
    x,names,strata,source,caveat=t
    bank=np.column_stack([bank_matrix(f,f["A"]),f["nuis"]])
    # Baseline may be reused only if it contains this same nuisance block.
    r0=baseline if baseline is not None and not f["nuis"].shape[1] else P.fit_arm(f["family"],bank,f["dense"],f["y"],f["groups"])
    r1=P.fit_arm(f["family"],np.column_stack([bank,x]),f["dense"],f["y"],f["groups"])
    rt=P.fit_arm(f["family"],x,f["dense"],f["y"],f["groups"])
    y,g=f["y"],f["groups"]
    c0,d0=r0["_oof_VA_nl0"],r0["_oof_VAT_nl0"]
    c1,d1=r1["_oof_VA_nl0"],r1["_oof_VAT_nl0"]
    result=dict(cell=cell,n_E=len(y),source=source,caveat=caveat,timing_names=names,
                timing_coverage=float(np.isfinite(x).any(axis=1).mean()),
                B1=dict(gap_before=r0["VAT_nl_mean"]-r0["VA_nl_mean"],
                        gap_with_timing=r1["VAT_nl_mean"]-r1["VA_nl_mean"],
                        timing_alone=rt["VA_nl_mean"],timing_plus_T=rt["VAT_nl_mean"],
                        boot_gap_reduction=P.gboot_dd(y,d0,c0,d1,c1,g,n_boot)),
                B2={k:BT.strata_readout(y,g,f["dense"],c1,d1,v,n_boot) for k,v in strata.items()},
                frame="same held-out E frame; stored frozen bank; grouped OOF seeds 0,1,2; seed-0 paired bootstrap")
    C.atomic_json(B.TD/"results/residual_battery"/f"b_timing_{cell}.json",result)
    return result
