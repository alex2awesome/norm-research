#!/usr/bin/env python3
"""G pilot-style full-population VA identity fit, evaluated on frozen E.

Separate from the comparable E-only four-arm experiment. Includes a linear
identity main-effect control and within-context AUC, so pooled gains alone are
never described as personalized criterion weighting.
"""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import scaling_builders as B
import scaling_contract as C
import scaling_cpu as CPU
import g_individual_taste as G
import readout_battery as P


def population(cell,b,f):
    if cell=="so_accepted":
        M=B.R._mod(B.TD/"scaleupC_layer1.py","full_so_bank",[B.TD])
        meta,A,V,g,_,ids=M.load_scaleupC_bank("so_votes",out=B.ROOT/"outputs/va_gemma_banks_so_votes")
        y=np.asarray(meta["ys"]["accepted_verdict"],float);keep=np.isfinite(y)
        positions={name:j for j,name in enumerate(meta["a_names"])}
        cols=[positions[c["name"]] for c in b["blocks"][0]["crits"]]
        return dict(ids=np.asarray(ids).astype(str)[keep],y=y[keep].astype(int),groups=np.asarray(g).astype(str)[keep],
                    X=np.column_stack([V[keep],A[keep][:,cols]]))
    if cell.startswith("nc_"):
        F2=B.R._mod(B.FUSION/"f2_deconf.py","full_identity_f2")
        a=F2.F2C.ADAPTERS[cell]()
        return dict(ids=np.asarray(a["ids"]).astype(str),y=np.asarray(a["y"]).astype(int),
                    groups=np.asarray(a["groups"]).astype(str),X=np.asarray(a["bank"]))
    if cell=="code_v3":
        from scaling_readout import bank_matrix
        return dict(ids=f["ids"],y=f["y"],groups=f["groups"],X=bank_matrix(f,f["A"]))
    raise ValueError(cell)


def run(cell):
    b=B.build(cell);f=C.frame(cell,b);p=population(cell,b,f)
    ix={key:i for i,key in enumerate(p["ids"])};ei=np.array([ix[key] for key in f["ids"]])
    assert len(ix)==len(p["ids"])
    assert np.array_equal(p["y"][ei],f["y"]) and np.array_equal(p["groups"][ei],f["groups"])
    X,y,g=p["X"],p["y"],p["groups"]
    folds=list(GroupKFold(min(5,len(set(g)))).split(X,y,g));results={}
    for name,identity in CPU.identity_sources(cell,p).items():
        predictions={key:[] for key in ("VA","VA_id")};lin={key:np.zeros(len(y)) for key in ("VA_linear","VA_linear_id")}
        seen=np.zeros(len(y),bool)
        counts=pd.DataFrame(dict(identity=identity,group=g)).dropna().drop_duplicates().groupby("identity").size()
        prolific=np.array([counts.get(key,0)>=5 for key in identity])
        for seed in (0,1,2):
            current={key:np.zeros(len(y)) for key in predictions}
            for tr,te in folds:
                count=pd.DataFrame(dict(identity=identity[tr],group=g[tr])).dropna().drop_duplicates().groupby("identity").size()
                levels=sorted(count[count>=5].index,key=lambda k:(-count[k],str(k)))[:254]
                vocab={key:i for i,key in enumerate(levels)}
                encoded=np.array([vocab.get(key,np.nan) for key in identity]);seen[te]=np.isfinite(encoded[te])
                for arm in current:
                    matrix=X if arm=="VA" else np.column_stack([X,encoded])
                    m=HistGradientBoostingClassifier(random_state=seed,categorical_features=None if arm=="VA" else [X.shape[1]],**G.GBM)
                    m.fit(matrix[tr],y[tr]);current[arm][te]=m.predict_proba(matrix[te])[:,1]
                if seed==0:
                    onehot=np.zeros((len(y),len(levels)))
                    valid=np.flatnonzero(np.isfinite(encoded));onehot[valid,encoded[valid].astype(int)]=1
                    for arm in lin:
                        matrix=X if arm=="VA_linear" else np.column_stack([X,onehot])
                        m=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),LogisticRegression(C=1.,max_iter=2000))
                        m.fit(matrix[tr],y[tr]);lin[arm][te]=m.predict_proba(matrix[te])[:,1]
            for arm in current:predictions[arm].append(current[arm])
        pred={arm:np.mean(value,axis=0)[ei] for arm,value in predictions.items()}
        pred.update({key:value[ei] for key,value in lin.items()})
        strata={}
        for tag,mask in (("all_E",np.ones(len(ei),bool)),("prolific_E",prolific[ei]),("seen_identity_E",seen[ei])):
            yy=f["y"][mask];gg=f["groups"][mask]
            if len(yy)<30 or len(set(yy))<2:
                strata[tag]=dict(n=len(yy),status="too small or single class");continue
            auc={key:float(roc_auc_score(yy,value[mask])) for key,value in pred.items()}
            strata[tag]=dict(n=len(yy),AUC=auc,gain=auc["VA_id"]-auc["VA"],
                             linear_main_effect_gain=auc["VA_linear_id"]-auc["VA_linear"],
                             boot_gain=P.gboot(yy,pred["VA_id"][mask],pred["VA"][mask],gg),
                             within_context={key:dict(zip(("auc","n_mixed_groups"),G.within_q_auc(yy,value[mask],gg))) for key,value in pred.items()})
        results[name]=dict(n_population=len(y),n_E=len(ei),coverage_E=float(np.mean([key is not None for key in identity[ei]])),
                           recurring_identity_test_coverage_E=float(seen[ei].mean()),identified=bool(seen[ei].any()),strata=strata)
        print("FULL_IDENTITY_DONE",cell,name,flush=True)
    out=dict(cell=cell,complete=True,results=results,
             protocol="G pilot-style VA fits on full bank population, evaluated on frozen E; training-fold-only identity vocabulary; ≥5 distinct contexts, top254 by training frequency; three HistGB seeds; linear main-effect control.",
             limitation="These VA models have more training rows than the E-only VAT fits; no mixed-training-frame gap-share ratio is reported. PR author is a submitter proxy; repository-disjoint folds cannot identify recurring repository effects.")
    C.atomic_json(CPU.RESULTS/f"g_individual_taste_{cell}_fullpopulation.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cell",required=True);a=p.parse_args();run(a.cell)
