#!/usr/bin/env python3
"""Complete appendix comparisons from frozen data; keep new results separate.

No collection, proposal generation, or LaTeX writes. Outputs are dated so that
an existing result is never silently replaced by a different evaluation.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs/paper3_table_completion_20260929"
RES = HERE / "results"


def mod(path, name):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / (name + ".json")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=lambda x: x.item()))
    tmp.replace(p)
    print("RESULT", p, flush=True)


def exact_logo(y, score, groups):
    """Exact group-deletion AUC via pair contributions, including tied scores."""
    finite = np.isfinite(score)
    y, score, groups = y[finite], score[finite], groups[finite]
    pos, neg = np.sort(score[y == 1]), np.sort(score[y == 0])
    positive_wins = (np.searchsorted(neg, score, side="left") +
                     np.searchsorted(neg, score, side="right")) / 2
    negative_losses = len(pos) - (np.searchsorted(pos, score, side="left") +
                                  np.searchsorted(pos, score, side="right")) / 2
    total = positive_wins[y == 1].sum()
    base = total / (len(pos) * len(neg))
    assert abs(base - roc_auc_score(y, score)) < 1e-12
    values = []
    for i, g in enumerate(np.unique(groups)):
        m = groups == g
        yp, yn = int(y[m].sum()), int((1 - y[m]).sum())
        denom = (len(pos) - yp) * (len(neg) - yn)
        if not denom:
            continue
        internal = roc_auc_score(y[m], score[m]) * yp * yn if yp and yn else 0
        remaining = (total - positive_wins[m & (y == 1)].sum()
                     - negative_losses[m & (y == 0)].sum() + internal) / denom
        if i < 10:
            assert abs(remaining - roc_auc_score(y[~m], score[~m])) < 1e-11
        values.append(remaining)
    return dict(auc=base, max_abs_delta=float(np.max(np.abs(np.array(values)-base))),
                n_groups=len(np.unique(groups)), n_valid_deletions=len(values))


def logo():
    r = mod(HERE / "robustness_battery.py", "completion_robustness")
    out = {}
    for cell in ("mathse_bounty", "so_accepted", "so_bounty"):
        p = RES / (cell + "_va_oof.npz")
        y, g, arms = r.load_arms(str(p))
        out[cell] = {a: exact_logo(y, s, g) for a, s in arms.items()}
        print(cell, out[cell], flush=True)
    save("logo", out)


def recover():
    out = {}
    for cell in ("jokes_community", "cw_community", "peer_verdict", "peer_revealed"):
        p = RES / "residual_battery" / ("harmonized_f_" + cell + ".json")
        d = json.loads(p.read_text())
        assert d["complete"] and d["C0_reproduction"]["passed"]
        out["holistic_"+cell] = dict(source=str(p.relative_to(ROOT)), result=d)
    for cell in ("cw_community", "mathse_accepted_verdict", "mathse_vote_score"):
        p = RES / ("rung1_removal_matched_" + cell + ".json")
        d = json.loads(p.read_text())
        assert all(np.isfinite(x["swap_rate"]) for x in d["points"])
        out["removal_"+cell] = dict(source=str(p.relative_to(ROOT)), result=d)
    p = RES / "cw_royalroad_verdict_vat_bakeoff.json"
    out["royalroad_market_fusion"] = dict(source=str(p.relative_to(ROOT)), result=json.loads(p.read_text()))
    p = HERE / "metric_discovery_comparison/out/readout/peer_verdict.json"
    out["discovery_iclr"] = dict(source=str(p.relative_to(ROOT)), result=json.loads(p.read_text()),
        bound_status="Not eligible: historical discovery was exploratory. Do not invent a sealed-campaign bound.")
    save("recovered_results", out)


def decay():
    m = mod(HERE / "fusion/f2_dense_decay.py", "completion_decay")
    m.RESULTS = OUT
    m.run_cell("bbc_mostread")
    # Same random-subset experiment, plus a row-permuted placebo at full K.
    _, ids, y, groups, dense, _ = m.DEC.load_E("bbc_mostread")
    _, n, _ = m.DEC.align("bbc_mostread", m.F2C.ADAPTERS["bbc_mostread"](), ids, y, groups)
    rng = np.random.default_rng(20260911)
    vals = [m.residual_auc_oof(dense, n[rng.permutation(len(n))], y, groups,
                             np.arange(n.shape[1])) for _ in range(20)]
    save("bbc_placebo", dict(n_channels=n.shape[1], n_repetitions=20,
         auc_mean=float(np.mean(vals)), auc_sd=float(np.std(vals)),
         placebo_drop=float(roc_auc_score(y, dense)-np.mean(vals))))


def fusion(cell):
    """Select fusion weight on eval, report all parents on identical test rows."""
    from scipy.stats import rankdata
    cfg = {
        "si_v2": "datasets/humor/style_invitational/va_v2/dense_standard_si_clean",
        "cw_royalroad_verdict": "datasets/creative-writing/royalroad_stubs/dense_standard",
    }
    d = ROOT / cfg[cell]
    oof_path = RES / (cell + ("_oof_with_ids.npz" if cell=="si_v2" else "_va_oof.npz"))
    z = np.load(oof_path, allow_pickle=True)
    keys = {str(k): i for i, k in enumerate(z["ids"])}
    assert len(keys) == len(z["ids"])
    va_key = next(k for k in ("VA_nl", "VA_nl_mean3", "VA") if k in z)
    rows = []
    for leg in ("eval", "test"):
        sp = pd.read_csv(d / "split" / (leg + ".csv"))
        preds = []
        for seed in (42, 1, 2):
            p = pd.read_csv(d / ("rm_out_seed" + str(seed)) / ("preds_"+leg+".csv"))
            assert len(p) == len(sp) and np.array_equal(p.judgement, sp.judgement)
            preds.append(p.prob.to_numpy())
        for rid, yy, gp, t in zip(sp.row_id.astype(str), sp.judgement, sp.group.astype(str), np.mean(preds, axis=0)):
            assert rid in keys, (cell, rid)
            k = keys[rid]
            assert int(z["y"][k]) == int(yy)
            rows.append((rid, int(yy), gp, leg, float(z[va_key][k]), t))
    f = pd.DataFrame(rows, columns=["id", "y", "group", "leg", "VA", "T"])
    assert f.id.is_unique
    ev, te = f.leg.eq("eval").to_numpy(), f.leg.eq("test").to_numpy()
    # Each split's empirical ranks use predictions only, never labels.
    ranks = np.zeros((len(f), 2))
    for mask in (ev, te):
        for j, col in enumerate(("VA", "T")):
            ranks[mask, j] = rankdata(f.loc[mask, col]) / mask.sum()
    weights = np.linspace(.05, .95, 19)
    eval_aucs = [roc_auc_score(f.y[ev], w*ranks[ev, 0]+(1-w)*ranks[ev, 1]) for w in weights]
    w = float(weights[int(np.argmax(eval_aucs))])
    fused = w*ranks[:, 0]+(1-w)*ranks[:, 1]
    mirror = mod(HERE / "fusion/direction1_mirror.py", "completion_fusion_mirror")
    result = dict(cell=cell, n_eval=int(ev.sum()), n_test=int(te.sum()), va_weight=w,
                  protocol="19 rank-mixture weights selected on eval; untouched test; existing three-seed T mean",
                  test={col:float(roc_auc_score(f.y[te], f.loc[te, col])) for col in ("VA", "T")},
                  VAT_test=float(roc_auc_score(f.y[te], fused[te])),
                  VAT_minus_VA=mirror.group_paired_boot(f.y[te].to_numpy(), fused[te], f.VA[te].to_numpy(), f.group[te].to_numpy()))
    f["VAT"] = fused
    f.to_csv(OUT / (cell+"_fusion_predictions.csv"), index=False)
    save(cell+"_fusion", result)


def temporal_prepare(cell):
    t = mod(HERE / "residual_battery/t_temporal.py", "completion_temporal")
    old = ROOT / "outputs/residual_battery/temporal" / cell
    dest = OUT / "temporal" / cell
    dest.mkdir(parents=True, exist_ok=True)
    v = json.loads((old / "va_readout.json").read_text())
    assert v["status"] == "ok"
    cutoff = v["cutoff_year"]  # preserve the published cutoff, not a newly selected one
    source = {
        "mathse_vote_score":"datasets/math/stackexchange/v2_va/dense_standard_mathse_vote_score",
        "mathse_accepted_verdict":"datasets/math/stackexchange/v2_va/dense_standard_mathse_accepted_verdict",
        "aops_curation":"datasets/math/aops/va/dense_standard",
        "nc_outcome":"datasets/notice-and-comment/v4/dense_llama/outcome",
    }
    if cell == "cw_community":
        cw = HERE / "closure/cw_community"
        corpus = pd.read_csv(ROOT / "datasets/creative-writing/writingprompts_modeling_clean.csv.gz")
        corpus["group"] = corpus.prompt_id.astype(str)
        corpus["row_id"] = corpus.text.map(lambda s: hashlib.sha1(str(s).encode()).hexdigest())
        corpus["story_hash"] = corpus.text.map(lambda s: hashlib.sha1(str(s).split("\n\nSTORY:",1)[-1].strip().encode()).hexdigest())
        wanted = set(corpus.story_hash)
        years = {}
        raw = ROOT / "datasets/creative-writing/writingprompts_comments.jsonl.gz"
        with gzip.open(raw, "rt", errors="replace") as f:
            for line in f:
                r = json.loads(line)
                h = hashlib.sha1(str(r.get("body", "")).strip().encode()).hexdigest()
                if h in wanted and r.get("created_utc"):
                    year = pd.Timestamp(float(r["created_utc"]), unit="s").year
                    years.setdefault(h, set()).add(year)
        corpus["year"] = corpus.story_hash.map(lambda h: next(iter(years[h])) if h in years and len(years[h]) == 1 else np.nan)
        splits = pd.read_csv(cw / "cw_promptid_dense_split.csv")
        sm = dict(zip(splits.prompt_id.astype(str), splits.dense_split))
        corpus["split_record"] = corpus.group.map(sm)
        # E texts and identifiers are frozen. Replace matching corpus rows with E rows.
        e = pd.read_csv(cw / "cw_honest_population.csv")
        e["row_id"] = e.id.astype(str); e["group"] = e.prompt_id.astype(str)
        e["year"] = t.years_for(cell, e.row_id, e.group)
        e["split_record"] = e.dense_split
        eh = set(e.text.map(lambda s: hashlib.sha1(str(s).encode()).hexdigest()))
        corpus = pd.concat([corpus[~corpus.row_id.isin(eh)], e], ignore_index=True)
    else:
        d = ROOT / source[cell]
        corpus = pd.read_csv(d / "data.csv")
        if cell == "aops_curation":
            # The newer dense_standard directory contains only a subset of the
            # original comparison. Recover its complete source and exact E ids.
            d = ROOT / "runs/aops_same_approach_dense_llama8b"
            corpus = pd.read_csv(d / "data_full.csv.gz")
            corpus["group"] = corpus.problem.astype(str)
            frame = [json.loads(l) for l in gzip.open(HERE/"fusion/t0_rows/aops_curation.texts.jsonl.gz","rt")]
            frame_z=np.load(HERE/"fusion/t0_rows/aops_curation.npz",allow_pickle=True)
            frame_meta={str(i):(str(g),int(y)) for i,g,y in zip(frame_z["ids"],frame_z["groups"],frame_z["y"])}
            by_text={(frame_meta[str(r["id"])][0],r["text"],frame_meta[str(r["id"])][1]):str(r["id"]) for r in frame}
            # Legacy data has repeated text with different recorded labels. Match
            # the evaluation record on group, text AND label; retain all other
            # source records under positional ids. These ids are never features.
            corpus["row_id"]=[by_text.get((str(g),s,int(y)),f"source_{i}")
                              for i,(g,s,y) in enumerate(zip(corpus.group,corpus.text,corpus.judgement))]
        if cell == "nc_outcome":
            records = [json.loads(l) for l in (ROOT / "datasets/notice-and-comment/v4/nc_vat_sample.jsonl").open()]
            # The source adapter has the exact text rendering used by the dense arm.
            c = mod(HERE / "closure/maps_batch1/cells.py", "completion_nc_cells")
            pop = c.load(cell)
            mapping = {hashlib.sha1(str(s).encode()).hexdigest():str(i) for s,i in zip(pop["texts"],pop["ids"])}
            corpus["row_id"] = corpus.text.map(lambda s:mapping.get(hashlib.sha1(str(s).encode()).hexdigest()))
            assert corpus.row_id.notna().all(), "NC dense text to document id join failed"
        corpus["row_id"] = corpus.row_id.astype(str)
        sm = {}
        for leg in ("train", "eval", "test"):
            split_dir = "split_full" if cell=="aops_curation" else "split"
            p = pd.read_csv(d / split_dir / (leg+".csv"))
            if "row_id" in p:
                sm.update({str(k):leg for k in p.row_id})
            else:
                lookup = dict(zip(corpus.text,corpus.row_id))
                sm.update({lookup[s]:leg for s in p.text})
        corpus["split_record"] = corpus.row_id.map(sm)
        corpus["year"] = t.years_for(cell, corpus.row_id, corpus.group)
    n_all = len(corpus)
    duplicates = int(corpus.row_id.duplicated().sum())
    if duplicates:
        repeated=corpus[corpus.row_id.duplicated(keep=False)]
        assert repeated.groupby("row_id").judgement.nunique().max()==1, "Repeated text has conflicting labels"
        assert repeated.groupby("row_id").group.nunique().max()==1, "Repeated identifier spans groups"
        corpus=corpus.drop_duplicates("row_id").copy()
    corpus = corpus[np.isfinite(corpus.year)].copy()
    assert corpus.row_id.is_unique, "duplicate temporal row ids"
    late = corpus.year > cutoff
    # Keep groups wholly apart. Early members of a late group are excluded from training.
    late_groups = set(corpus.loc[late,"group"].astype(str))
    early = ~late & ~corpus.group.astype(str).isin(late_groups)
    eval_groups = set(corpus.loc[early & corpus.split_record.eq("eval"),"group"].astype(str))
    if not eval_groups:
        eval_groups = {g for g in corpus.loc[early,"group"].astype(str) if int(hashlib.md5(g.encode()).hexdigest()[:8],16)%10 == 0}
    ev = early & corpus.group.astype(str).isin(eval_groups)
    train = early & ~ev
    parts = {"train":corpus[train], "eval":corpus[ev], "test":corpus[late]}
    testids = set(parts["test"].row_id)
    z = np.load(old/"va_preds.npz", allow_pickle=True)
    target = set(str(i) for i,y in zip(z["ids"],z["year"]) if np.isfinite(y) and y>cutoff)
    assert target <= testids, (cell,"missing dated E rows",len(target-testids))
    cols = ["text","judgement","group","row_id"]
    (dest/"split").mkdir(exist_ok=True)
    for leg,p in parts.items():
        assert len(p)>0 and p.judgement.nunique()==2, (cell,leg,"empty or one-class split")
        p[cols].to_csv(dest/"split"/(leg+".csv"),index=False)
    pd.concat(parts.values())[cols].to_csv(dest/"data.csv",index=False)
    for name in ("va_preds.npz","va_readout.json"):
        shutil.copy2(old/name,dest/name)
    manifest = dict(cell=cell,cutoff_year=cutoff,n_source=n_all,n_dated=len(corpus),n_duplicate_rows_removed=duplicates,
        n_early_rows_excluded_for_group_overlap=int((~late & ~early).sum()),
        sizes={k:len(p) for k,p in parts.items()},n_late_E=len(target),
        protocol="Published cutoff and E readout preserved; early training groups disjoint from late groups; frozen Llama recipe")
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print("TEMPORAL_READY",manifest,flush=True)


def temporal_readout(cell):
    t = mod(HERE / "residual_battery/t_temporal.py", "completion_temporal")
    t.OUT = OUT / "temporal"
    t.readout(cell)


def small_prepare(cell):
    """Freeze grouped outer test folds, with separate grouped validation."""
    from sklearn.model_selection import GroupKFold
    sc = mod(HERE/"scaleupC_layer1.py","completion_small_sc")
    b = sc.CELLS[cell]()
    ids = np.asarray(b["ids"]).astype(str)
    if cell=="snl_asr":
        p = pd.read_csv(ROOT/"datasets/humor/snl_cut_for_time/snl_population_asr.csv.gz")
    else:
        p = pd.DataFrame([json.loads(l) for l in gzip.open(ROOT/"datasets/creative-writing/royalroad_magazine_cell/rr_magazine_population_v3.jsonl.gz","rt")])
    assert p.row_id.is_unique
    p = p.set_index(p.row_id.astype(str)).loc[ids].copy()
    assert np.array_equal(p.judgement.astype(int),b["y"])
    p["group"] = np.asarray(b["groups"]).astype(str)
    y = p.judgement.astype(int).to_numpy();g=p.group.to_numpy()
    dest=OUT/"small_cv"/cell;dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/"features.npz",ids=ids,y=y,groups=g,V=b["V"],VA=np.column_stack([b["V"],b["A"]]))
    folds=[]
    for i,(pool,te) in enumerate(GroupKFold(5).split(np.zeros(len(y)),y,g)):
        # First deterministic grouped inner fold; no outcome-driven split search.
        tr0,ev0=next(GroupKFold(min(4,len(np.unique(g[pool])))).split(np.zeros(len(pool)),y[pool],g[pool]))
        tr,ev=pool[tr0],pool[ev0]
        parts=dict(train=tr,eval=ev,test=te)
        folder=dest/("fold"+str(i));(folder/"split").mkdir(parents=True,exist_ok=True)
        for leg,idx in parts.items():
            assert len(np.unique(y[idx]))==2,(cell,i,leg,"one-class split")
            p.iloc[idx][["text","judgement","group","row_id"]].to_csv(folder/"split"/(leg+".csv"),index=False)
        p[["text","judgement","group","row_id"]].to_csv(folder/"data.csv",index=False)
        folds.append({k:v.tolist() for k,v in parts.items()})
    (dest/"folds.json").write_text(json.dumps(folds))
    (dest/"manifest.json").write_text(json.dumps(dict(cell=cell,n=len(y),positives=int(y.sum()),groups=len(set(g)),
        protocol="Five group-disjoint outer folds; four-fold grouped inner validation; fixed Llama recipe seed42; all tuning uses inner validation"),indent=2))
    print("SMALL_CV_READY",cell,len(y),flush=True)


def small_readout(cell):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from scipy.stats import rankdata
    d=OUT/"small_cv"/cell;z=np.load(d/"features.npz",allow_pickle=True)
    folds=json.loads((d/"folds.json").read_text());y=z["y"];groups=z["groups"]
    preds={a:np.full(len(y),np.nan) for a in ("V","VA","T","VAT")};weights=[]
    for i,f in enumerate(folds):
        tr,ev,te=[np.array(f[k],int) for k in ("train","eval","test")]
        held=np.r_[ev,te];n=len(ev)
        tp=[]
        for leg,idx in (("eval",ev),("test",te)):
            p=pd.read_csv(d/("fold"+str(i))/"rm_out_seed42"/("preds_"+leg+".csv"))
            assert np.array_equal(p.judgement,y[idx]);tp.extend(p.prob)
        tp=np.array(tp);preds["T"][te]=tp[n:]
        for arm in ("V","VA"):
            x=z[arm].astype(float)
            yp=np.mean([HistGradientBoostingClassifier(max_iter=400,learning_rate=.06,max_leaf_nodes=31,random_state=s)
                        .fit(x[tr],y[tr]).predict_proba(x[held])[:,1] for s in (0,1,2)],axis=0)
            preds[arm][te]=yp[n:]
        vr=np.r_[rankdata(yp[:n])/n,rankdata(yp[n:])/len(te)]
        dr=np.r_[rankdata(tp[:n])/n,rankdata(tp[n:])/len(te)]
        ws=np.linspace(.05,.95,19)
        w=float(ws[np.argmax([roc_auc_score(y[ev],w*vr[:n]+(1-w)*dr[:n]) for w in ws])])
        weights.append(w);preds["VAT"][te]=w*vr[n:]+(1-w)*dr[n:]
    assert all(np.isfinite(v).all() for v in preds.values())
    mirror=mod(HERE/"fusion/direction1_mirror.py","completion_small_mirror")
    result=dict(cell=cell,n=len(y),positives=int(y.sum()),n_groups=len(set(groups)),
        auc={k:float(roc_auc_score(y,v)) for k,v in preds.items()},validation_selected_VA_weights=weights,
        VAT_minus_VA=mirror.group_paired_boot(y,preds["VAT"],preds["VA"],groups),
        T_minus_VA=mirror.group_paired_boot(y,preds["T"],preds["VA"],groups),
        protocol="Same outer test rows for V/VA/T/VAT; trained on same outer training groups; validation-only selection; small samples remain imprecise")
    np.savez_compressed(d/"predictions.npz",ids=z["ids"],y=y,groups=groups,**preds)
    (d/"readout.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)


def agency():
    """Evaluate all agency variants outside the fit-and-discovery partition."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    nc=HERE/"closure/nc_responded"
    lib=mod(nc/"nc_closure_lib.py","completion_agency_lib")
    read=mod(nc/"readout.py","completion_agency_read")
    pop=lib.load_population(); _,split,dsplit,_,_=lib.load_splits()
    y=np.asarray(pop["y"],int);groups=np.asarray(pop["docket"]).astype(str);ag=np.asarray(pop["agency"]).astype(str)
    train=np.asarray(split)=="fit_mine";dense=np.asarray(read.load_dense(),float)
    test=~train & np.isin(dsplit,["eval","test"]) & np.isfinite(dense)
    assert not (set(groups[train]) & set(groups[test])), "Agency train/test docket overlap"
    rounds,_=read.load_round_scores([1,2,3,4,5])
    base=np.column_stack([pop["V"],pop["A"],rounds])
    z=np.load(nc/"round91_scores.npz",allow_pickle=True)
    ids=list(map(str,z["crit_ids"]));x=np.asarray(z["X"],float)
    criteria=json.loads((nc/"round91_proposals_blinded.json").read_text())["criteria"]
    owner={c["id"]:c["agency"] for c in criteria}
    report=json.loads((nc/"round91_score_report.json").read_text())
    keep=[i for i,k in enumerate(ids) if not report.get("per_criterion",{}).get(k,{}).get("collapsed")]
    x=x[:,keep];ids=[ids[i] for i in keep]
    def fit(a):
        return np.mean([HistGradientBoostingClassifier(max_iter=300,learning_rate=.06,max_leaf_nodes=15,random_state=s)
                        .fit(a[train],y[train]).predict_proba(a[test])[:,1] for s in (0,1,2)],axis=0)
    pooled=fit(base);allp=fit(np.column_stack([base,x]));yt=y[test];at=ag[test]
    results={}
    for a in sorted(set(owner.values())):
        own=[i for i,k in enumerate(ids) if owner[k]==a];other=[i for i,k in enumerate(ids) if owner[k]!=a]
        m=at==a
        if m.sum()<20 or len(np.unique(yt[m]))<2:
            results[a]=dict(n_test=int(m.sum()),eligible=False,reason="Fewer than 20 test rows or one test class")
            continue
        p_own=fit(np.column_stack([base,x[:,own]]));p_other=fit(np.column_stack([base,x[:,other]]))
        preds=dict(pooled=pooled,own=p_own,others=p_other,all=allp,T=dense[test])
        results[a]=dict(n_test=int(m.sum()),eligible=True,n_criteria=len(own),
            auc={k:float(roc_auc_score(yt[m],v[m])) for k,v in preds.items()})
        print("AGENCY",a,results[a],flush=True)
    save("agency_matched",dict(protocol="Three-seed fixed HistGB fit on fit_mine; all arms on identical discovery-disjoint and dense-held-out rows",agencies=results))


def vexec():
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    vm=pd.read_parquet(HERE/"closure/code_v3/abank_rescore/V_matrix_v3.parquet")
    f=pd.read_parquet(ROOT/"outputs/vexec/code_deep/stage2/features.parquet")
    assert vm.row_id.is_unique and f.row_id.is_unique
    vcols=[k for k in vm if k.startswith(("ve_","vt_")) or k=="n_review_comments"]
    x=vm.merge(f,on="row_id",suffixes=("","_new"),validate="one_to_one")
    assert (x.judgement==x.judgement_new).all() and (x.repo==x.repo_new).all()
    x["share_deps_exist"]=x.n_deps_exist/x.n_deps_checked.replace(0,np.nan)
    ec=["share_deps_exist","n_deps_missing","bandit_high","bandit_medium","bandit_low","any_high"]
    y=x.judgement.astype(int).to_numpy();g=x.repo.astype(str).to_numpy()
    folds=list(GroupKFold(min(5,len(set(g)))).split(x,y,g));out={}
    for arm,cols in dict(V=vcols,executable=ec,V_plus_executable=vcols+ec).items():
        matrix=x[cols].astype(float);oof=np.full(len(y),np.nan)
        for tr,te in folds:
            model=make_pipeline(SimpleImputer(strategy="mean"),StandardScaler(),LogisticRegression(max_iter=2000))
            model.fit(matrix.iloc[tr],y[tr]);oof[te]=model.predict_proba(matrix.iloc[te])[:,1]
        assert np.isfinite(oof).all()
        out[arm]=float(roc_auc_score(y,oof))
    save("vexec_code_deep",dict(n=len(y),n_repositories=len(set(g)),auc=out,
         coverage={k:float(x[k].notna().mean()) for k in ec},
         protocol="Identical joined rows, grouped five-fold OOF, original logistic readout; stored dependency and bandit checks"))


def standard_prepare(cell):
    assert cell=="code_v3"
    source=ROOT/"datasets/code-review/dense_standard_v3"
    dest=OUT/"standard"/cell;(dest/"split").mkdir(parents=True,exist_ok=True)
    parts={}
    for leg in ("train","eval","test"):
        p=pd.read_csv(source/"split"/(leg+".csv"))
        parts[leg]=pd.DataFrame(dict(text=p.text,judgement=p.judgement.astype(int),group=p.repo.astype(str),
            row_id=p.repo.astype(str)+"/"+p.pr_number.astype(str)))
    assert pd.concat(parts.values()).row_id.is_unique
    for a,b in (("train","eval"),("train","test"),("eval","test")):
        assert not (set(parts[a].group)&set(parts[b].group))
    for leg,p in parts.items():p.to_csv(dest/"split"/(leg+".csv"),index=False)
    pd.concat(parts.values()).to_csv(dest/"data.csv",index=False)
    (dest/"manifest.json").write_text(json.dumps(dict(source=str(source),sizes={k:len(p) for k,p in parts.items()},
        protocol="Frozen repository-disjoint splits; paper standard Llama8B LoRA r16 alpha32, 1024 tokens, 2 epochs, seed42, eval selection"),indent=2))


def frame_readout(cell):
    d1=mod(HERE/"fusion/direction1_mirror.py","completion_frame_mirror")
    z=np.load(HERE/"fusion/t0_rows"/(cell+".npz"),allow_pickle=True)
    meta=json.loads((HERE/"fusion/t0_rows"/(cell+".meta.json")).read_text())
    y=z["y"].astype(int);g=z["groups"].astype(str);t=z["dense"].astype(float);x=z["VA_raw"].astype(float)
    if cell=="code_v3":
        data=OUT/"standard/code_v3";lookup={}
        for leg in ("eval","test"):
            sp=pd.read_csv(data/"split"/(leg+".csv"));p=pd.read_csv(data/"rm_out_seed42"/("preds_"+leg+".csv"))
            assert np.array_equal(sp.judgement,p.judgement)
            lookup.update({str(k):(int(yy),float(v)) for k,yy,v in zip(sp.row_id,sp.judgement,p.prob)})
        assert all(str(k) in lookup for k in z["ids"])
        assert np.array_equal(y,[lookup[str(k)][0] for k in z["ids"]])
        t=np.array([lookup[str(k)][1] for k in z["ids"]])
    fit=d1.fit_arm(meta["family"],x,t,y,g)
    result=dict(cell=cell,n=len(y),positives=int(y.sum()),groups=len(set(g)),T=float(roc_auc_score(y,t)),
        VA=fit["VA_nl_mean"],VAT=fit["VAT_nl_mean"],
        T_minus_VA=d1.group_paired_boot(y,t,fit["_oof_VA_nl0"],g),
        VAT_minus_VA=d1.group_paired_boot(y,fit["_oof_VAT_nl0"],fit["_oof_VA_nl0"],g),
        protocol="All models on the frozen E rows; three-seed mean AUCs; paired intervals use frozen seed0 predictions")
    if cell=="peer_verdict":
        # The peer scorer's 17 programmatic features precede the 154 base metrics.
        vf=d1.fit_arm(meta["family"],x[:,:17],t,y,g)
        result["V"]=vf["VA_nl_mean"]
    save("frame_"+cell,result)


def metadata():
    """Recover counts with their exact population, without mixing frames."""
    paths=set(RES.glob("*_va_oof.npz"))|set(RES.glob("*_oof_with_ids.npz"))|set((HERE/"fusion/t0_rows").glob("*.npz"))
    rows=[]
    for p in sorted(paths):
        z=np.load(p,allow_pickle=True)
        if "y" not in z:continue
        y=z["y"].astype(int)
        if y.ndim!=1:continue
        assert set(np.unique(y)) <= {0,1}
        row=dict(source=str(p.relative_to(ROOT)),n=len(y),positives=int(y.sum()),negatives=int((1-y).sum()))
        if "groups" in z:row["groups"]=len(np.unique(z["groups"].astype(str)))
        if "ids" in z:row["ordered_ids_sha256"]=hashlib.sha256("\n".join(z["ids"].astype(str)).encode()).hexdigest()
        rows.append(row)
    save("population_counts",dict(populations=rows,rule="Each count belongs to its named source; no transfer across evaluation populations"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["logo","recover","decay","fusion","temporal_prepare","temporal_readout","small_prepare","small_readout","agency","vexec","standard_prepare","frame_readout","metadata"])
    ap.add_argument("--cell")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fn = globals()[a.job]
    fn(a.cell) if a.cell else fn()
    print("COMPLETION_JOB_DONE",a.job,a.cell,flush=True)
