#!/usr/bin/env python3
"""Step 1 of the gap measurement-validity checks (2026-12-13, CPU): for every master-table task with a full model,
assemble per-row held-out scores of the articulated model and of the full model ON THE SAME ROWS, with group ids.

One frame per task -> gap_frames_20261213/<task>.npz  (ids, y, groups, one vector per candidate model, named
full__<name> or art__<name>), and gap_assemble_perrow_20261213.json with the source, the size and the AUC of every
candidate. Nothing outside this folder is written.

Three kinds of frame (the "tier" field):
  A_dump     all held-out rows of the task's fusion frame E. Source: results/goodhart_v2/<task>.npz (fusion/goodhart_v2_dump.py):
             T = text model (mean of its seeds), VA = articulated model refit on E (terminal bank: V + base criteria + mined
             rounds; grouped 5-fold, three seeds), VAT = the same fit with T as one more column.  BBC most-read has no stored
             dump; gap_bbc_frame_dump_20261213.py builds it by the same recipe.
             Extra articulated candidates on the same rows where a vector fitted on the FULL population (grouped out of
             fold) and read on E is on disk: fusion/t0_rows/<task>.bank_full_oof_E.npy (f2_matched.py stage 1: the enriched
             bank; four tasks), results/homepage_curation_storygrouped_oof.npz (the master table's VA), and
             gap_frames_20261213/<task>__bank_fullpop_oof_E.npz when gap_fullpop_articulated_20261213.py has been run.
  A_bakeoff  the bake-off test leg of the three tasks whose text-model prediction files are on this laptop (Stack Overflow
             accepted, Stack Overflow bounty, Math.SE bounty): VA = results/<task>_va_oof.npz VA_nl (full-population out of
             fold, the master table's VA), T = mean of seeds 42/1/2, VAT = the fusion variant chosen on the eval leg
             (rank_mean or eval_weighted_rank, as chandra_vat_bakeoff_persub.py / the stored *_vat_bakeoff.json).
  B_ref      tasks whose text-model prediction files are NOT on this laptop. The only per-row full-model scores here are
             those of the task's hashed sample of held-out human rows (the "reference rows" of rung2/pools_ext, at most
             400): dense_scores_<task>__open.csv (family real; ONE text-model seed, 42) and select_scores_<task>__open.csv
             (bank_score = articulated model refit on the task's held-out frame, out of fold). Labels and groups from
             tasks2.REG[task]["frame"](). Where the master table's own VA vector is on disk (results/<task>_va_oof.npz,
             results/cw_wigleaf_curation_oof.npz) it is added as a second articulated candidate on the same rows.
             Removal tasks (label 1 = removed) are oriented as the plane files are: label 1 = kept.

python3 gap_assemble_perrow_20261213.py
"""
import csv, glob, gzip, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent; TD = HERE.parent; NR = TD.parents[1]; RES = TD / "results"; FUS = TD / "fusion"; PX = TD / "rung2" / "pools_ext"
OUT = HERE / "gap_frames_20261213"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE))
import gap_master_table_20261213 as MT  # noqa: E402
csv.field_size_limit(10 ** 9)
auc = lambda y, p: float(roc_auc_score(y, p))

DUMP = ["code_v3", "mathse_accepted_verdict", "aops_curation", "mathse_vote_score", "nc_responded", "nc_outcome", "peer_verdict", "peer_curation",
        "peer_revealed", "press_verdict", "homepage_curation_storygrouped", "bbc_mostread", "cw_community", "hashtagwars_verdict", "jokes_community"]
BAKE = {"so_accepted": "datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc", "so_bounty": "datasets/stackoverflow-votes/so_bounty/dense_standard_so_bounty",
        "mathse_bounty": "datasets/math-se/mathse_bounty/dense_standard_mathse_bounty"}
REF = ["compet_editorial", "so_votes", "journalism_tweets", "kindle_scout", "cw_wigleaf_curation", "rr_community", "chandra_cw_v2", "jokes_removal_v2", "chandra_humor_v2", "si_v2"]
L1_VA = {"journalism_tweets": ("journalism_tweets_va_oof.npz", "VA_nl"), "kindle_scout": ("kindle_scout_va_oof.npz", "VA_nl"), "rr_community": ("rr_community_va_oof.npz", "VA_nl"),
         "chandra_cw_v2": ("chandra_cw_v2_va_oof.npz", "VA_nl"), "jokes_removal_v2": ("jokes_removal_v2_va_oof.npz", "VA_nl"), "chandra_humor_v2": ("chandra_humor_v2_va_oof.npz", "VA_nl"),
         "cw_wigleaf_curation": ("cw_wigleaf_curation_oof.npz", "VA_nl_mean3")}
# rows behind the master-table value of a B_ref task (test leg of its bake-off or of its text model), for the labelled rescaling of the reference-row SE
MASTER_FRAME_N = {"so_votes": (1220, "text model test split, so_votes_ledger.json T_info"), "si_v2": (797, "text model test split, si_v2_ledger.json T_info"),
                  "cw_wigleaf_curation": (1568, "cross-fitted text model over the whole population (ledger note 2026-09-10)"),
                  "compet_editorial": (999, "master-table row population; its text model of record (ModernBERT) is not on this laptop")}


def save(task, tier, ids, y, groups, full, art, notes, extra=None):
    y = np.asarray(y).astype(int); groups = np.asarray(groups).astype(str); ids = np.asarray(ids).astype(str)
    assert len(set(map(len, [ids, y, groups] + list(full.values()) + list(art.values())))) == 1
    arrs = {f"full__{k}": np.asarray(v, float) for k, v in full.items()}; arrs.update({f"art__{k}": np.asarray(v, float) for k, v in art.items()})
    np.savez_compressed(OUT / f"{task}.npz", ids=ids, y=y, groups=groups, **arrs)
    m = dict(task=task, tier=tier, n=int(len(y)), n_groups=int(len(set(groups))), pos_share=float(y.mean()),
             auc_full={k: auc(y, v) for k, v in full.items()}, auc_art={k: auc(y, v) for k, v in art.items()}, notes=notes)
    m["full_best"] = max(m["auc_full"], key=m["auc_full"].get); m["art_best"] = max(m["auc_art"], key=m["auc_art"].get)
    m["gap_frame"] = m["auc_full"][m["full_best"]] - m["auc_art"][m["art_best"]]
    m.update(extra or {}); return m


def dump_frame(task):
    f = RES / "goodhart_v2" / f"{task}.npz"; src = f"results/goodhart_v2/{task}.npz"
    if task == "bbc_mostread":
        f = OUT / "bbc_mostread__dump_recipe.npz"; src = "gap_frames_20261213/bbc_mostread__dump_recipe.npz (gap_bbc_frame_dump_20261213.py, frozen fit_arm recipe)"
        if not f.exists():
            f = OUT / "bbc_mostread__fixedgbm.npz"; src = "gap_frames_20261213/bbc_mostread__fixedgbm.npz (gap_bbc_frame_fixedgbm_20261213.py: fixed gradient-boosting settings, NOT the fit_arm grid)"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True); ids = [str(i) for i in z["ids"]]; y = z["y"].astype(int); pos = {i: k for k, i in enumerate(ids)}
    full = {"T": z["T"], "VAT_Efit": z["VAT"]}; art = {"VA_Efit": z["VA"]}; notes = [src]
    v3 = FUS / "dense_data" / ("v3grid_press_verdict_gemma" if task == "press_verdict" else f"v3grid_{task}")
    if (v3 / "rm_out_seed42" / "preds_test.csv").exists():   # fused text model with the criteria in its prompt ("V3"), one seed; the master table's VAT on several rows
        parts = []
        for leg in ("eval", "test"):
            sp = pd.read_csv(v3 / "split" / f"{leg}.csv", usecols=["judgement", "did"], dtype=str, keep_default_na=False); p = pd.read_csv(v3 / "rm_out_seed42" / f"preds_{leg}.csv")
            assert len(sp) == len(p) and (p["judgement"].astype(int).values == sp["judgement"].astype(int).values).all(), f"{task}: V3 order-join fail"
            sp["prob"] = p["prob"].values; parts.append(sp)
        s = pd.concat(parts, ignore_index=True); vp = dict(zip(s["did"].astype(str), s["prob"].astype(float)))
        if len(vp) == len(s) and all(i in vp for i in ids):
            assert (s.set_index("did").loc[ids, "judgement"].astype(int).values == y).all(), f"{task}: V3 label mismatch"
            full["VAT_V3"] = np.array([vp[i] for i in ids]); notes.append(f"fusion/dense_data/{v3.name}/rm_out_seed42/preds_{{eval,test}}.csv joined by id")
        else:
            notes.append(f"fusion/dense_data/{v3.name} NOT used: covers {sum(i in vp for i in ids)} of {len(ids)} rows of the frame")
    b = FUS / "t0_rows" / f"{task}.bank_full_oof_E.npy"
    if b.exists():                                           # enriched bank fitted on the full population, read on E (f2_matched.py stage 1)
        r = np.load(FUS / "t0_rows" / f"{task}.npz", allow_pickle=True); rid = [str(i) for i in r["ids"]]; o = np.load(b)
        if len(rid) == len(o) and len(set(rid)) == len(rid) and set(rid) == set(ids):
            ix = np.array([{i: k for k, i in enumerate(rid)}[i] for i in ids]); assert (r["y"].astype(int)[ix] == y).all()
            art["bank_fullpop_f2matched"] = o[ix]; notes.append(f"fusion/t0_rows/{task}.bank_full_oof_E.npy joined by id")
        else:
            notes.append(f"fusion/t0_rows/{task}.bank_full_oof_E.npy NOT used: ids do not match the dump")
    if task == "homepage_curation_storygrouped":             # the master table's own VA: full-population out of fold, by id
        h = np.load(RES / "homepage_curation_storygrouped_oof.npz", allow_pickle=True); hp = {str(i): k for k, i in enumerate(h["ids"])}
        ix = np.array([hp[i] for i in ids]); assert (h["y"].astype(int)[ix] == y).all()
        art["VA_L1_fullpop"] = h["VA_nl_mean3"][ix]; notes.append("results/homepage_curation_storygrouped_oof.npz VA_nl_mean3 joined by id")
    g = OUT / f"{task}__bank_fullpop_oof_E.npz"
    if g.exists():                                           # this folder's own full-population fit (gap_fullpop_articulated_20261213.py)
        q = np.load(g, allow_pickle=True); qp = {str(i): k for k, i in enumerate(q["ids"])}; ix = np.array([qp[i] for i in ids]); assert (q["y"].astype(int)[ix] == y).all()
        art["bank_fullpop_refit"] = q["oof"][ix]; notes.append(f"gap_frames_20261213/{task}__bank_fullpop_oof_E.npz joined by id")
    ex = {}; mf = Path(str(f).replace(".npz", ".meta.json"))
    if mf.exists():
        ex["n_criteria"] = [int(json.load(open(mf))["p"]), "columns of the bank fitted on the frame (programs + base criteria + mined rounds), " + mf.name]
    tx = FUS / "t0_rows" / f"{task}.texts.jsonl.gz"
    if tx.exists():
        with gzip.open(tx, "rt") as fh:
            L = [len(json.loads(l).get("text", "")) for l in fh if l.strip()]
        ex["text_chars_mean"] = [float(np.mean(L)), f"all {len(L)} rows of fusion/t0_rows/{tx.name} (the text model's input)"]
    return save(task, "A_dump", ids, y, z["groups"], full, art, notes, ex)


def bake_frame(task, T2):
    d = NR / BAKE[task]; z = np.load(RES / f"{task}_va_oof.npz", allow_pickle=True); pos = {str(i): k for k, i in enumerate(z["ids"])}
    va_all, y_all, g_all = z["VA_nl"].astype(float), z["y"].astype(int), np.array([str(g) for g in z["groups"]])
    legs = {}
    for leg in ("eval", "test"):
        sp = pd.read_csv(d / "split" / f"{leg}.csv", usecols=["row_id", "judgement"]); per = []
        for s in (42, 1, 2):
            p = pd.read_csv(d / f"rm_out_seed{s}" / f"preds_{leg}.csv"); assert len(p) == len(sp) and (p["judgement"].values == sp["judgement"].values).all(), f"order-join fail {task} {leg} {s}"
            per.append(p["prob"].values.astype(float))
        idx = np.array([pos[r] for r in sp["row_id"].astype(str)]); assert (y_all[idx] == sp["judgement"].astype(int).values).all()
        legs[leg] = dict(ids=sp["row_id"].astype(str).values, y=y_all[idx], va=va_all[idx], t=np.mean(per, 0), g=g_all[idx])
    r01 = lambda x: rankdata(x) / (len(x) + 1); ev, te = legs["eval"], legs["test"]
    wa = max(auc(ev["y"], ev["va"]) - .5, 1e-3); wt = max(auc(ev["y"], ev["t"]) - .5, 1e-3)
    var = {"rank_mean": (r01(ev["va"]) + r01(ev["t"]), r01(te["va"]) + r01(te["t"])), "eval_weighted_rank": (wa * r01(ev["va"]) + wt * r01(ev["t"]), wa * r01(te["va"]) + wt * r01(te["t"]))}
    win = max(var, key=lambda k: auc(ev["y"], var[k][0])); bk = json.load(open(RES / f"{task}_vat_bakeoff.json"))
    chk = dict(stored_winner=bk["winner_by_eval"], reproduced_winner=win, stored_test=bk["table"], reproduced_test=dict(VA_alone=round(auc(te["y"], te["va"]), 4), T_alone=round(auc(te["y"], te["t"]), 4), VAT=round(auc(te["y"], var[win][1]), 4)))
    ex = dict(bakeoff_check=chk, n_eval=int(len(ev["y"])))
    tl = pd.read_csv(d / "split" / "test.csv", usecols=["text"], dtype=str, keep_default_na=False)["text"].str.len()
    ex["text_chars_mean"] = [float(tl.mean()), f"{len(tl)} test rows of {BAKE[task]}/split/test.csv (the text model's input)"]
    bl = dict(T2.get(task)["frame"]()["blocks"]); ex["n_criteria"] = [int(bl["V"] + bl["A_base"]), "programs + base criteria of the stored bank (tasks2 frame blocks V and A_base; the master-table VA has no mined rounds)"]
    return save(task, "A_bakeoff", te["ids"], te["y"], te["g"], {"T": te["t"], "VAT_bakeoff": var[win][1]}, {"VA_L1_fullpop": te["va"]},
                [f"results/{task}_va_oof.npz", BAKE[task] + " (test leg; fusion weights from the eval leg)"], ex)


def ref_frame(task, T2):
    T = T2.get(task); fr = T["frame"](); flip = bool(T.get("flip"))
    yE = np.asarray(fr["y"]).astype(int); gE = np.asarray(fr["groups"]).astype(str); pos = {str(i): k for k, i in enumerate(fr["ids"])}
    f = PX / f"select_scores_{task}__open.csv"; fd = PX / f"dense_scores_{task}__open.csv"
    A = {r["id"]: float(r["bank_score"]) for r in csv.DictReader(open(f)) if r["family"] == "real"}
    D = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(fd)) if r["family"] == "real"}
    ids = [i for i in A if i in D and i in pos]; ix = np.array([pos[i] for i in ids])
    y = yE[ix]; g = gE[ix]; a = np.array([A[i] for i in ids]); d = np.array([D[i] for i in ids])
    if flip:
        y = 1 - y; d = 1 - d                                # label 1 = kept; the stored bank_score was already fitted on 1 - y (select_ext.py)
    art = {"VA_Efit_plane": a}; notes = [f"rung2/pools_ext/{f.name}", f"rung2/pools_ext/{fd.name}", f"tasks2 frame: {len(yE)} held-out rows, {len(set(gE))} groups", f"flip={flip}"]
    if task in L1_VA:
        z = np.load(RES / L1_VA[task][0], allow_pickle=True); zp = {str(i): k for k, i in enumerate(z["ids"])}
        if all(i in zp for i in ids):
            jx = np.array([zp[i] for i in ids]); v = z[L1_VA[task][1]].astype(float)[jx]; yz = z["y"].astype(int)[jx]
            assert ((1 - yz if flip else yz) == y).all(), f"{task}: label mismatch against {L1_VA[task][0]}"
            art["VA_L1_fullpop"] = 1 - v if flip else v; notes.append(f"results/{L1_VA[task][0]} {L1_VA[task][1]} joined by id")
        else:
            notes.append(f"results/{L1_VA[task][0]} NOT used: {sum(i not in zp for i in ids)} reference ids absent")
    bkf = RES / f"{task}_vat_bakeoff.json"; ex = dict(n_heldout_frame=int(len(yE)), n_groups_heldout_frame=int(len(set(gE))), pos_share_heldout_frame_raw_label=float(yE.mean()),
                                                     n_criteria=[int(np.asarray(fr["bank"]).shape[1]), "columns of the stored bank on the task's held-out frame (tasks2 frame)"])
    try:
        L = [len(r.get("text", "")) for r in T["refs"]()]; ex["text_chars_mean"] = [float(np.mean(L)), f"{len(L)} reference rows (tasks2 refs(), the text model's input)"]
    except Exception as e:
        ex["text_chars_mean"] = [None, f"not read: {type(e).__name__}"]
    if bkf.exists():
        bk = json.load(open(bkf)); ex["master_frame_n"] = [int(bk["n_test"]), f"bake-off test leg, results/{bkf.name}"]; ex["stored_vat_test_ci95_rowlevel"] = [bk["VAT_bakeoff_test"]] + bk["winner_test_ci95"]
    elif task in MASTER_FRAME_N:
        ex["master_frame_n"] = list(MASTER_FRAME_N[task])
    return save(task, "B_ref", ids, y, g, {"T_seed42": d}, art, notes, ex)


def main():
    cwd = os.getcwd(); os.chdir(PX); sys.path.insert(0, str(PX))
    import tasks2 as T2
    out, M = {}, MT.master()
    for t in MT.KEYS:
        try:
            m = dump_frame(t) if t in DUMP else bake_frame(t, T2) if t in BAKE else ref_frame(t, T2) if t in REF else None
        except Exception as e:                                   # a task that cannot be assembled is reported, not guessed
            m = None; print(f"{t}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        if m is None:
            out[t] = dict(task=t, tier=None, notes=["no per-row scores of both models on this laptop"]); print(f"{t}: not covered", flush=True); continue
        mm = M[t]; m["master"] = dict(full=mm["full"], full_col=mm["full_col"], art=mm["art"], art_col=mm["art_col"], gap=mm["gap"], gap_plain=mm["gap_plain"])
        m["d_full"] = m["auc_full"][m["full_best"]] - mm["full"]; m["d_art"] = m["auc_art"][m["art_best"]] - mm["art"]; m["d_gap"] = m["gap_frame"] - mm["gap"]; m["d_gap_plain"] = m["gap_frame"] - mm["gap_plain"]
        out[t] = m
        print(f"{t:32s} {m['tier']:9s} n {m['n']:6d} g {m['n_groups']:5d} | full {m['full_best']:12s} {m['auc_full'][m['full_best']]:.3f} (master {mm['full']:.3f}) | art {m['art_best']:22s} "
              f"{m['auc_art'][m['art_best']]:.3f} (master {mm['art']:.3f}) | gap {m['gap_frame']:+.3f} master {mm['gap']:+.3f} plain {mm['gap_plain']:+.3f} | other art {[(k, round(v, 3)) for k, v in m['auc_art'].items() if k != m['art_best']]}", flush=True)
    os.chdir(cwd)
    cov = [t for t in out if out[t]["tier"]]
    json.dump(dict(tasks=out, n_master_rows_with_gap=len(MT.KEYS), n_covered=len(cov), tiers={k: [t for t in cov if out[t]["tier"] == k] for k in ("A_dump", "A_bakeoff", "B_ref")},
                   not_covered=[t for t in out if not out[t]["tier"]], excluded_master_rows=MT.EXCLUDED), open(HERE / "gap_assemble_perrow_20261213.json", "w"), indent=1)
    print("covered", len(cov), "of", len(MT.KEYS))


if __name__ == "__main__":
    main()
