#!/usr/bin/env python3
"""ROB-1e judge-family robustness readout for the two closure cells rescored on sk2
(2026-09-10): reddit-jokes community (closure rounds r1-r6) and N&C responded (r1-r5).

Two frames per judge, both grouped 5-fold out-of-fold (GroupKFold on the cell's group
column), linear and gradient-boosted heads:

 (i)  FULL BANK  -- the number the sweep is for.  A_full(judge) = the cell's BASE bank
      rescored by the judge (47 / 198 criteria, {1,.5,0,NA}) + every mined round's
      A-ROUTED criteria rescored by the judge (65 / 69 criteria, 0-10).  Reported:
      A_full, V+A_full, and the base bank alone (A_base, V+A_base -- the master table's
      VA frame).  record_sk3 = the same bank from the sk3 arm-of-record Gemma matrices.
 (ii) PARTIAL (final round only) -- the final round's criteria under the judge, alone
      (A), with V (V+A), and on top of the RECORD-scored base bank (VAbase_plus_A).
      Labelled partial; kept because it is what the first lane produced.

Heads / imputation (frozen Layer-3 convention): linear = StandardScaler + LogReg(C=1,
max_iter=2000); GBM = HistGB(31 leaves, lr .06, 400 iters, early stop), AUC averaged over
seeds {0,1,2}; closure_core.clean_fit / clean_apply on the TRAIN fold only.  A uniform
collapse gate (modal share > .98 or a single value) is applied to every judge's bank.

Frames: FULL (all rows), HONEST_NOMINE (rows outside the mining slice -- no proposer
ever read them), MONITOR_FULL (the frozen VA-honest decision population).

If a judge's matrix is missing but its *_parts/main_*.npy checkpoints exist (a crash
after scoring), the matrix is assembled from the parts -- never rescored.

CPU only.  Usage:
  python rob1e_readout_cells.py --cell jokes_community [--only qwen14b,phi4] [--skip-partial]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TD = Path(__file__).resolve().parent
CLOSURE = TD / "closure"
REPO = TD.parents[1]
RESULTS = TD / "results"
OUTPUTS = REPO / "outputs"
sys.path.insert(0, str(CLOSURE / "jokes_community"))  # closure_core (generic), cells
import closure_core as L  # noqa: E402

GBM = {"max_leaf_nodes": 31, "learning_rate": 0.06, "max_iter": 400}
SEEDS = (0, 1, 2)
N_ANCHOR_ROWS = 150

CELLS = {
    "jokes_community": dict(
        closure=CLOSURE / "jokes_community", final_tag="jokes_community_r6", final_round=6,
        round_tags=[f"jokes_community_r{r}" for r in range(1, 7)],
        id_key="row_id", report_suffix="_score_report.json",
        splits="jokes_community_splits.json", population="jokes_community_population.csv",
        pop_id="id", group_name="LDA topic (50)",
        master_table={"V": .634, "VA": .689, "VA_mined": .721, "T": .747, "VAT": .760,
                      "note": "paper-3 main.tex master table row (VA = 47-criterion base bank; "
                              "+mined = base + closure rounds); frame differs from this readout"},
    ),
    "nc_responded": dict(
        closure=CLOSURE / "nc_responded", final_tag="round5", final_round=5,
        round_tags=[f"round{r}" for r in range(1, 6)],
        id_key="doc_id", report_suffix="_score_report.json",
        splits="nc_responded_splits.json", population="nc_responded_population.csv",
        pop_id="doc_id", group_name="docket",
        master_table={"V": .711, "VA": .775, "VA_mined": .791, "T": .817, "VAT": .832,
                      "note": "paper-3 main.tex master table row (VA = 198-rubric base bank; "
                              "+mined = base + closure rounds); frame differs from this readout"},
    ),
}


# ------------------------------------------------------------------ cells ----
def load_cell(cell):
    c = CELLS[cell]
    if cell == "jokes_community":
        import cells as JC  # noqa: E402  (closure/jokes_community/cells.py)
        meta, A_base, V, groups, _shard, ids = JC._load_bank()
        A_base = np.where(np.isfinite(A_base), A_base, np.nan)
        a_base_names = [str(s) for s in meta["a_names"]]
        y = np.array(meta["ys"][JC.Y_KEY], dtype=float).astype(int)
        v_names = [str(s) for s in meta["v_names"]]
        rows = json.loads((c["closure"] / c["splits"]).read_text())["rows"]
        by = {r["id"]: r for r in rows}
        mining = np.array([by[i]["in_mining_slice"] for i in ids])
        monf = np.array([by[i]["in_monitor_full"] for i in ids])
        assert all(by[i]["group"] == g for i, g in zip(ids, groups))
    else:
        sys.path.insert(0, str(c["closure"]))
        import nc_closure_lib as NL  # noqa: E402
        pop = NL.load_population()
        _summary, _split, _dsplit, mining, monf = NL.load_splits()
        ids, y, groups, V = pop["doc_id"], pop["y"], pop["docket"], pop["V"]
        A_base, a_base_names, v_names = pop["A"], pop["a_names"], pop["v_names"]
        rows = json.loads((c["closure"] / c["splits"]).read_text())["rows"]
        assert [r["doc_id"] for r in rows] == list(ids), "splits order != population order"
    ids = np.array([str(s) for s in ids], dtype=object)
    groups = np.array([str(g) for g in groups], dtype=object)
    return dict(ids=ids, y=np.asarray(y).astype(int), groups=groups, V=np.asarray(V, float),
                A_base=np.asarray(A_base, float), a_base_names=a_base_names, v_names=v_names,
                mining=np.asarray(mining, bool), monitor_full=np.asarray(monf, bool),
                a_ids={t: routed_ids(cell, t) for t in c["round_tags"]})


def routed_ids(cell, r_tag):
    rf = json.loads((CELLS[cell]["closure"] / f"{r_tag}_routing_final.json").read_text())
    if "final" in rf and rf["final"] and "final_route" in rf["final"][0]:
        return [x["blind_id"] for x in rf["final"] if x.get("final_route") == "A"]
    return [x["id"] for x in rf["A"]]


# ------------------------------------------------------------ score files ----
def population_ids(cell):
    import csv
    c = CELLS[cell]
    with open(c["closure"] / c["population"], newline="") as fh:
        return [r[c["pop_id"]] for r in csv.DictReader(fh)]


def all_criteria_ids(cell, r_tag):
    c = CELLS[cell]
    if cell == "jokes_community":
        sel = json.loads((c["closure"] / f"{r_tag}_species.json").read_text())["selected"]
        return [s["blind_id"] for s in sel]
    blind = json.loads((c["closure"] / f"{r_tag}_proposals_blinded.json").read_text())
    return [x["id"] for x in blind["criteria"]]


def _reorder(X, zid, ids):
    pos = {i: k for k, i in enumerate(zid)}
    return X[np.array([pos[i] for i in ids])]


def load_round(cell, d, r_tag, ids, prefer_all=False):
    """A judge's (or the record's) round matrix aligned to `ids`.  Tries <d>/rounds/ (A-routed
    run), then <d>/ (all-criteria run) -- reversed with prefer_all -- then parts.
    Returns (X, crit_ids, source, Xanchor, tags)."""
    c = CELLS[cell]
    cands = [d / "rounds" / f"{r_tag}_scores.npz", d / f"{r_tag}_scores.npz"]
    if prefer_all:
        cands = cands[::-1]
    for p in cands:
        if p.exists():
            z = np.load(p, allow_pickle=True)
            cids = [str(s) for s in z["crit_ids"]]
            X = _reorder(z["X"].astype(float), np.array([str(s) for s in z[c["id_key"]]]), ids)
            return X, cids, str(p), z["Xanchor"].astype(float), [str(s) for s in z["anchor_tags"]]
    # assemble from parts (all-criteria layout only; the A-routed layout is known too)
    for p, cids in ((d / "rounds" / f"{r_tag}_scores_parts", routed_ids(cell, r_tag)),
                    (d / f"{r_tag}_scores_parts", all_criteria_ids(cell, r_tag))):
        files = sorted(p.glob("main_*.npy"), key=lambda q: int(q.stem.split("_")[1])) if p.exists() else []
        if not files:
            continue
        pids = population_ids(cell)
        n_all = len(pids) + N_ANCHOR_ROWS
        flat = np.concatenate([np.load(f) for f in files])
        if flat.size != n_all * len(cids):
            print(f"    [{d.name}/{r_tag}] parts incomplete ({flat.size}/{n_all * len(cids)}); skip")
            continue
        X = flat.reshape(n_all, len(cids))
        tags = ["anchor_pos", "anchor_neg", "anchor_scram"] * (N_ANCHOR_ROWS // 3)
        return (_reorder(X[:len(pids)], np.array(pids, dtype=object), ids), cids,
                str(p) + " (assembled from parts)", X[len(pids):], tags)
    return None, [], None, None, None


def load_base(cell, d, cell_d):
    """A judge's base-bank matrix aligned to the cell order (record: the sk3 bank matrices)."""
    if d == CELLS[cell]["closure"]:
        return cell_d["A_base"], "record sk3 bank matrices", None
    p = d / "base_bank_scores.npz"
    if p.exists():
        z = np.load(p, allow_pickle=True)
        X = _reorder(z["X"].astype(float), np.array([str(s) for s in z["ids"]]), cell_d["ids"])
        rep = d / "base_bank_scores.report.json"
        return X, str(p), (json.loads(rep.read_text()) if rep.exists() else None)
    parts = d / "base_bank_scores_parts"
    files = sorted(parts.glob("main_*.npy"), key=lambda q: int(q.stem.split("_")[1])) if parts.exists() else []
    if files:
        pids = population_ids(cell)
        k = cell_d["A_base"].shape[1]
        flat = np.concatenate([np.load(f) for f in files])
        if flat.size == (len(pids) + N_ANCHOR_ROWS) * k:
            X = flat.reshape(len(pids) + N_ANCHOR_ROWS, k)[:len(pids)]
            return _reorder(X, np.array(pids, dtype=object), cell_d["ids"]), str(parts) + " (assembled)", None
        print(f"    [{d.name}/base] parts incomplete ({flat.size}/{(len(pids) + N_ANCHOR_ROWS) * k})")
    return None, None, None


def anchor_battery(Xanc, tags):
    tags = np.array(tags)
    with np.errstate(all="ignore"):
        item = np.nanmean(Xanc, axis=1)
    out = {"n_anchor_rows_all_NA": int(np.isnan(Xanc).all(axis=1).sum())}
    pv, nv, sv = item[tags == "anchor_pos"], item[tags == "anchor_neg"], item[tags == "anchor_scram"]
    for k, v in (("anchor_pos", pv), ("anchor_neg", nv), ("anchor_scram", sv)):
        out[k] = {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1))}
    fin = lambda a: np.where(np.isfinite(a), a, -1.0)  # noqa: E731
    out["pos_vs_neg_auc"] = float(roc_auc_score([1] * len(pv) + [0] * len(nv), fin(np.concatenate([pv, nv]))))
    out["coherent_vs_scrambled_auc"] = float(roc_auc_score(
        [1] * (len(pv) + len(nv)) + [0] * len(sv), fin(np.concatenate([pv, nv, sv]))))
    out["ordering_holds_on_means"] = bool(np.nanmean(pv) > np.nanmean(nv) > np.nanmean(sv))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def gate_columns(X):
    """Uniform collapse gate: keep columns with >1 distinct value and modal share <= .98."""
    keep = []
    for j in range(X.shape[1]):
        col = X[:, j]
        ok = col[~np.isnan(col)]
        if len(ok) == 0:
            continue
        vals, counts = np.unique(ok, return_counts=True)
        if len(vals) <= 1 or counts.max() / len(ok) > 0.98:
            continue
        keep.append(j)
    return np.array(keep, dtype=int)


def spearman_cols(Xa, Xb):
    rho = []
    for k in range(Xa.shape[1]):
        xa, xb = Xa[:, k], Xb[:, k]
        ok = np.isfinite(xa) & np.isfinite(xb)
        if ok.sum() > 50 and np.std(xa[ok]) > 0 and np.std(xb[ok]) > 0:
            rho.append(float(spearmanr(xa[ok], xb[ok]).statistic))
    return {"mean": round(float(np.mean(rho)), 4) if rho else None,
            "median": round(float(np.median(rho)), 4) if rho else None, "n": len(rho)}


# ----------------------------------------------------------------- fitting ----
def oof_auc(X, y, groups, gbm=True):
    """Grouped 5-fold OOF AUC; linear always, GBM = mean over seeds of the OOF AUC."""
    n_groups = len(np.unique(groups))
    folds = list(GroupKFold(n_splits=min(5, n_groups)).split(np.zeros(len(y)), groups=groups))
    lin = np.zeros(len(y))
    gb = {s: np.zeros(len(y)) for s in SEEDS} if gbm else {}
    for tr, te in folds:
        keep, meds = L.clean_fit(X[tr])
        Xtr, Xte = L.clean_apply(X[tr], keep, meds), L.clean_apply(X[te], keep, meds)
        if Xtr.shape[1] == 0:
            lin[te] = 0.5
            for s in gb:
                gb[s][te] = 0.5
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        clf.fit(Xtr, y[tr])
        lin[te] = clf.predict_proba(Xte)[:, 1]
        for s in gb:
            m = HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1,
                                               n_iter_no_change=20, random_state=s, **GBM)
            m.fit(Xtr, y[tr])
            gb[s][te] = m.predict_proba(Xte)[:, 1]
    out = {"lin": float(roc_auc_score(y, lin))}
    if gbm:
        per = [float(roc_auc_score(y, gb[s])) for s in SEEDS]
        out["gbm"] = float(np.mean(per))
        out["gbm_per_seed"] = per
    return out


def frame_masks(cell_d):
    return {
        "FULL": np.ones(len(cell_d["y"]), bool),
        "HONEST_NOMINE": ~cell_d["mining"],
        "MONITOR_FULL": cell_d["monitor_full"],
    }


def r4(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def readout_partial(cell_d, X, cids, final_tag, v_cache):
    """(ii) final-round criteria alone / with V / on the record base bank."""
    y, g, V, Ab = cell_d["y"], cell_d["groups"], cell_d["V"], cell_d["A_base"]
    a_ids = cell_d["a_ids"][final_tag]
    idx = {cid: k for k, cid in enumerate(cids)}
    A = X[:, [idx[c] for c in a_ids if c in idx]]
    has_all = len(cids) == len(all_criteria_ids_cached(final_tag, cids))
    res = {}
    for fname, m in frame_masks(cell_d).items():
        vc = v_cache.setdefault(fname, {})
        if "V" not in vc:
            vc["V"] = oof_auc(V[m], y[m], g[m])
        if "VAbase" not in vc:
            vc["VAbase"] = oof_auc(np.column_stack([V[m], Ab[m]]), y[m], g[m])
        r = {"n": int(m.sum()), "n_groups": int(len(np.unique(g[m]))), "pos": float(y[m].mean()),
             "V_lin": vc["V"]["lin"], "V_gbm": vc["V"]["gbm"],
             "VAbase_record_lin": vc["VAbase"]["lin"], "VAbase_record_gbm": vc["VAbase"]["gbm"]}
        a = oof_auc(A[m], y[m], g[m])
        va = oof_auc(np.column_stack([V[m], A[m]]), y[m], g[m])
        vba = oof_auc(np.column_stack([V[m], Ab[m], A[m]]), y[m], g[m])
        r.update({"A_lin": a["lin"], "A_gbm": a["gbm"], "VA_lin": va["lin"], "VA_gbm": va["gbm"],
                  "VA_max": max(va["lin"], va["gbm"]),
                  "VAbase_record_plus_A_lin": vba["lin"], "VAbase_record_plus_A_gbm": vba["gbm"],
                  "gain_over_VAbase_record_gbm": vba["gbm"] - vc["VAbase"]["gbm"]})
        if has_all:
            aa = oof_auc(X[m], y[m], g[m])
            vaa = oof_auc(np.column_stack([V[m], X[m]]), y[m], g[m])
            r.update({"A_all_lin": aa["lin"], "A_all_gbm": aa["gbm"],
                      "VA_all_lin": vaa["lin"], "VA_all_gbm": vaa["gbm"]})
        res[fname] = r4(r)
    return res, A.shape[1]


_ALL_IDS = {}


def all_criteria_ids_cached(final_tag, cids):
    return _ALL_IDS.get(final_tag, cids)


def readout_full(cell_d, Ab_j, Ar_j, v_cache):
    """(i) full bank under one judge: A_full = base(judge) + rounds(judge)."""
    y, g, V = cell_d["y"], cell_d["groups"], cell_d["V"]
    blocks = [b for b in (Ab_j, Ar_j) if b is not None]
    A_full = np.column_stack(blocks)
    keep = gate_columns(A_full)
    A_full_g = A_full[:, keep]
    res = {}
    for fname, m in frame_masks(cell_d).items():
        vc = v_cache.setdefault(fname, {})
        if "V" not in vc:
            vc["V"] = oof_auc(V[m], y[m], g[m])
        r = {"n": int(m.sum()), "n_groups": int(len(np.unique(g[m]))), "pos": float(y[m].mean()),
             "V_lin": vc["V"]["lin"], "V_gbm": vc["V"]["gbm"]}
        a = oof_auc(A_full_g[m], y[m], g[m])
        va = oof_auc(np.column_stack([V[m], A_full_g[m]]), y[m], g[m])
        r.update({"A_full_lin": a["lin"], "A_full_gbm": a["gbm"],
                  "VA_full_lin": va["lin"], "VA_full_gbm": va["gbm"],
                  "VA_full_max": max(va["lin"], va["gbm"])})
        if Ab_j is not None:
            kb = gate_columns(Ab_j)
            ab = oof_auc(Ab_j[:, kb][m], y[m], g[m])
            vab = oof_auc(np.column_stack([V[m], Ab_j[:, kb][m]]), y[m], g[m])
            r.update({"A_base_lin": ab["lin"], "A_base_gbm": ab["gbm"],
                      "VA_base_lin": vab["lin"], "VA_base_gbm": vab["gbm"],
                      "VA_base_max": max(vab["lin"], vab["gbm"])})
        res[fname] = r4(r)
    return res, int(A_full.shape[1]), int(A_full.shape[1] - len(keep))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, choices=list(CELLS))
    ap.add_argument("--judges-dir", default=None, help="default outputs/rob1e_<cell>; one sub-dir per judge")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="comma list of judge tags to (re)compute")
    ap.add_argument("--skip-partial", action="store_true")
    ap.add_argument("--skip-full", action="store_true")
    a = ap.parse_args()
    c = CELLS[a.cell]
    jdir = Path(a.judges_dir) if a.judges_dir else OUTPUTS / f"rob1e_{a.cell}"
    out = Path(a.out) if a.out else RESULTS / f"rob1e_{a.cell}_judges.json"

    cell_d = load_cell(a.cell)
    ids = cell_d["ids"]
    _ALL_IDS[c["final_tag"]] = all_criteria_ids(a.cell, c["final_tag"])
    n_routed = {t: len(v) for t, v in cell_d["a_ids"].items()}
    print(f"[{a.cell}] n={len(ids)} groups={len(np.unique(cell_d['groups']))} V={cell_d['V'].shape[1]} "
          f"A_base={cell_d['A_base'].shape[1]} A-routed per round={n_routed} (total {sum(n_routed.values())})")
    for f, m in frame_masks(cell_d).items():
        print(f"  frame {f}: n={int(m.sum())} groups={len(np.unique(cell_d['groups'][m]))}")

    sources = {"record_sk3": c["closure"]}
    if jdir.exists():
        for d in sorted(p for p in jdir.iterdir() if p.is_dir()):
            sources[d.name] = d
    prev = json.loads(out.read_text()) if out.exists() else {}
    judges = dict(prev.get("judges", {}))
    only = set(a.only.split(",")) if a.only else None

    # record matrices (for agreement) -- final round + all rounds + base
    rec_final = load_round(a.cell, c["closure"], c["final_tag"], ids)
    rec_rounds = {t: load_round(a.cell, c["closure"], t, ids) for t in c["round_tags"]}
    v_cache = {}
    for tag, d in sources.items():
        if only and tag not in only:
            continue
        entry = dict(judges.get(tag, {}))
        entry["judge_dir"] = str(d)
        # ---------------- (ii) partial: final round --------------------------
        Xf, cids_f, src_f, Xanc_f, tags_f = load_round(a.cell, d, c["final_tag"], ids, prefer_all=True)
        if Xf is None:
            print(f"  [{tag}] no final-round scores yet")
        else:
            rep_p = Path(src_f.split(" ")[0]).with_name(f"{c['final_tag']}{c['report_suffix']}")
            anchors = None
            if rep_p.exists():
                anc = json.loads(rep_p.read_text()).get("anchors") or {}
                if anc and "error" not in anc:
                    anchors = {k: v for k, v in anc.items() if k != "per_criterion"}
            if anchors is None and Xanc_f is not None:
                anchors = anchor_battery(Xanc_f, tags_f)
            idx_r = {cid: k for k, cid in enumerate(rec_final[1])}
            common = [cid for cid in cids_f if cid in idx_r]
            entry["final_round"] = {
                "source": src_f, "n_criteria_scored": len(cids_f), "na": round(float(np.isnan(Xf).mean()), 4),
                "n_rows_all_NA": int(np.isnan(Xf).all(axis=1).sum()),
                "n_collapsed": int(Xf.shape[1] - len(gate_columns(Xf))), "anchors": anchors,
                "spearman_vs_record_per_criterion": spearman_cols(
                    Xf[:, [cids_f.index(x) for x in common]], rec_final[0][:, [idx_r[x] for x in common]])}
            if not a.skip_partial:
                frames, n_a = readout_partial(cell_d, Xf, cids_f, c["final_tag"], v_cache)
                entry["partial_final_round"] = {"n_A_routed": n_a, "frames": frames}
                f = frames["FULL"]
                print(f"  [{tag}] PARTIAL r{c['final_round']}: A lin {f['A_lin']:.4f} gbm {f['A_gbm']:.4f} | "
                      f"VA lin {f['VA_lin']:.4f} gbm {f['VA_gbm']:.4f} | +base(record) gbm "
                      f"{f['VAbase_record_plus_A_gbm']:.4f} (gain {f['gain_over_VAbase_record_gbm']:+.4f})")
        # ---------------- (i) full bank ----------------------------------------
        if a.skip_full:
            judges[tag] = entry
            continue
        Ab, src_b, rep_b = load_base(a.cell, d, cell_d)
        rounds_X, rounds_names, present, missing, rho_rounds = [], [], [], [], []
        for t in c["round_tags"]:
            X, cids, src, _, _ = load_round(a.cell, d, t, ids)
            want = cell_d["a_ids"][t]
            if X is None or not all(w in cids for w in want):
                missing.append(t)
                continue
            cols = [cids.index(w) for w in want]
            rounds_X.append(X[:, cols])
            rounds_names += [f"{t}:{w}" for w in want]
            present.append(t)
            rX, rcids = rec_rounds[t][0], rec_rounds[t][1]
            rho_rounds.append(spearman_cols(X[:, cols], rX[:, [rcids.index(w) for w in want]]))
        Ar = np.column_stack(rounds_X) if rounds_X else None
        fb = {"base_source": src_b, "rounds_present": present, "rounds_missing": missing,
              "complete": bool(Ab is not None and not missing)}
        if Ab is not None:
            fb["base_na"] = round(float(np.isnan(Ab).mean()), 4)
            fb["base_n_collapsed"] = int(Ab.shape[1] - len(gate_columns(Ab)))
            fb["base_spearman_vs_record_per_criterion"] = spearman_cols(Ab, cell_d["A_base"])
            if rep_b:
                fb["base_anchors"] = rep_b.get("anchors")
        if rho_rounds:
            fb["rounds_spearman_vs_record_mean"] = round(float(np.mean(
                [r["mean"] for r in rho_rounds if r["mean"] is not None])), 4)
        if Ab is None and Ar is None:
            print(f"  [{tag}] FULL BANK: nothing scored yet")
        else:
            frames, n_full, n_gated = readout_full(cell_d, Ab, Ar, v_cache)
            fb.update({"n_A_full": n_full, "n_gated_out": n_gated, "frames": frames})
            f = frames["FULL"]
            extra = (f" | base alone: A {f['A_base_gbm']:.4f} VA {f['VA_base_gbm']:.4f}"
                     if "A_base_gbm" in f else " | base MISSING")
            print(f"  [{tag}] FULL BANK ({'complete' if fb['complete'] else 'INCOMPLETE'}; "
                  f"{n_full} cols, {n_gated} gated): A_full lin {f['A_full_lin']:.4f} gbm {f['A_full_gbm']:.4f} | "
                  f"VA_full lin {f['VA_full_lin']:.4f} gbm {f['VA_full_gbm']:.4f}{extra}")
        entry["full_bank"] = fb
        judges[tag] = entry

    result = {
        "cell": a.cell, "final_round": c["final_round"], "group_column": c["group_name"],
        "bank": {"base": f"{cell_d['A_base'].shape[1]} criteria ({'1/.5/0/NA' })",
                 "mined_rounds_A_routed": n_routed, "n_A_full": cell_d["A_base"].shape[1] + sum(n_routed.values())},
        "frames": {"FULL": "every population row", "HONEST_NOMINE": "rows outside the mining slice (no proposer "
                   "ever read them)", "MONITOR_FULL": "frozen VA-honest decision population"},
        "protocol": "GroupKFold(5) OOF; linear = StandardScaler+LogReg(C=1); GBM = HistGB(31 leaves, lr .06, "
                    "400 iters, early stop) mean AUC over seeds 0,1,2; train-fold median imputation + "
                    "degenerate-column drop (closure_core.clean_fit); uniform collapse gate modal>.98",
        "readouts": {"full_bank": "(i) A_full(judge) = base bank + all rounds' A-routed criteria, all rescored by "
                                  "the judge; record_sk3 = sk3 record matrices",
                     "partial_final_round": "(ii) final round only; VAbase_record_plus_A stacks the judge's final "
                                            "round on the RECORD-scored base bank (partial frame)"},
        "V_block": {"n_features": int(cell_d["V"].shape[1]), "names": cell_d["v_names"]},
        "master_table_reference": c["master_table"],
        "judges": judges,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"[{a.cell}] wrote {out}")


if __name__ == "__main__":
    main()
