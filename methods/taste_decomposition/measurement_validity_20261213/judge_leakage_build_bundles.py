#!/usr/bin/env python3
"""Judge-leakage check (measurement validity, 2026-12-13): build one row-aligned bundle per task.

A bundle holds, for one task of the judge-family sweep (paper 3, SI app:family-robustness):
ids, y, groups, the verifiable block V, the RECORD judge's criterion matrix A_rec (Gemma-4-31B)
and every alternative judge's matrix on the same criteria, all joined BY ROW ID to the record order.
Nothing is scored here; only existing matrices are read.  CPU only, read-only on every input.

Two modes
  --mode shards   math.SE bounty / SO bounty: outputs/va_gemma_banks_<task>/*_shard*.npz (record)
                  and outputs/rob1_<tag>_banks_<task>/ (alternatives).  Runs where those dirs are (sk3).
  --mode rob1e    joke upvotes / N&C responded (full banks: base + every mined round's A-routed
                  criteria) through rob1e_readout_cells.load_cell / load_base / load_round, and story
                  upvotes (outputs/rob1e_cw/cw_<tag>_scores.npz).  Runs on the laptop, where the
                  sk2-scored matrices and the stored readouts live.

Usage
  python judge_leakage_build_bundles.py --mode shards --repo <repo> --out <dir>
  python judge_leakage_build_bundles.py --mode rob1e  --repo <repo> --out <dir>
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

BOUNTY_TASKS = ("mathse_bounty", "so_bounty")
# judge tags of the frozen-prompt sweep; the *tpl tags are the per-judge template-optimised
# reruns (different prompt wrapper), kept as separate judges and never used for reproducibility
BOUNTY_TAGS = ("llama31_70b", "qwen14b", "phi4", "gemma2_9b", "llama31_8b", "mistral7b",
               "llama31_70btpl", "mistral7btpl")


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def save(out, task, d):
    p = Path(out) / f"judge_leakage_bundle_{task}.npz"
    if p.exists():
        raise SystemExit(f"refusing to overwrite {p}")
    np.savez_compressed(p, **d)
    print(f"[{task}] wrote {p}  n={len(d['y'])} V={d['V'].shape[1]} A={d['A_rec'].shape[1]} "
          f"judges={list(d['judge_tags'])}", flush=True)


# ------------------------------------------------------------------ shards ----
def load_shard_dir(d, name):
    """Same layout and ordering as scaleupC_layer1.load_scaleupC_bank (meta item order)."""
    d = Path(d)
    meta = json.loads((d / f"{name}_meta.json").read_text())
    Xs, Vs, ids, names = [], [], [], None
    si = 0
    while (d / f"{name}_shard{si}.npz").exists():
        z = np.load(d / f"{name}_shard{si}.npz", allow_pickle=True)
        Xs.append(z["X"].astype(float)); Vs.append(z["V"].astype(float))
        ids += [str(s) for s in z["ids"].tolist()]
        nm = [str(s) for s in z["a_names"]]
        assert names is None or names == nm, f"{d}: a_names differ across shards"
        names = nm
        si += 1
    if not Xs:
        raise FileNotFoundError(f"no shards for {name} under {d}")
    X, V = np.vstack(Xs), np.vstack(Vs)
    assert len(set(ids)) == len(ids), f"{d}: duplicate ids"
    pos = {i: k for k, i in enumerate(ids)}
    item_ids = [str(s) for s in meta["item_ids"]]
    idx = np.array([pos[i] for i in item_ids])
    return meta, X[idx], V[idx], item_ids, names, si


def build_shards(repo, out):
    for task in BOUNTY_TASKS:
        rec_dir = repo / f"outputs/va_gemma_banks_{task}"
        meta, A_rec, V, ids, names, nsh = load_shard_dir(rec_dir, task)
        y = np.array(meta["ys"]["bounty"], dtype=float)
        assert np.isfinite(y).all()
        groups = np.array([str(g) for g in meta["item_groups"]], dtype=object)
        d = dict(task=task, ids=np.array(ids, dtype=object), y=y.astype(int), groups=groups, V=V,
                 v_names=np.array([str(s) for s in meta["v_names"]], dtype=object),
                 A_rec=A_rec, a_names=np.array(names, dtype=object),
                 a_block=np.array(["base"] * len(names), dtype=object))
        tags, src = [], {"record": f"{rec_dir} ({nsh} shards)"}
        pos = {i: k for k, i in enumerate(ids)}
        for tag in BOUNTY_TAGS:
            jd = repo / f"outputs/rob1_{tag}_banks_{task}"
            if not glob.glob(str(jd / f"{task}_shard*.npz")):
                print(f"[{task}] {tag}: no matrices under {jd}", flush=True)
                continue
            _m, Xj, Vj, idj, nmj, nshj = load_shard_dir(jd, task)
            assert nmj == names, f"{task}/{tag}: criterion bank mismatch"
            assert set(idj) == set(ids), f"{task}/{tag}: id set mismatch"
            pj = {i: k for k, i in enumerate(idj)}
            order = np.array([pj[i] for i in ids])
            Xj, Vj = Xj[order], Vj[order]
            # V never consults the judge: must be identical in the judge's shards
            assert np.allclose(np.nan_to_num(Vj, nan=-9), np.nan_to_num(V, nan=-9)), f"{task}/{tag}: V differs"
            d[f"A_{tag}"] = Xj
            tags.append(tag)
            src[tag] = f"{jd} ({nshj} shards)"
        d["judge_tags"] = np.array(tags, dtype=object)
        d["info"] = json.dumps({"sources": src, "group_column": "meta item_groups", "y": "meta ys.bounty",
                                "frame": "all rows of the bank"})
        save(out, task, d)


# ------------------------------------------------------------------- rob1e ----
def build_rob1e(repo, out):
    td = repo / "methods" / "taste_decomposition"
    sys.path.insert(0, str(td))
    import rob1e_readout_cells as R  # noqa: E402  (the readout whose functions are reused)

    for cell in ("jokes_community", "nc_responded"):
        c = R.CELLS[cell]
        cd = R.load_cell(cell)
        ids = cd["ids"]
        jdir = R.OUTPUTS / f"rob1e_{cell}"

        def full_bank(d):
            """base + every round's A-routed criteria under one judge dir, aligned to ids."""
            Ab, src_b, _ = R.load_base(cell, d, cd)
            if Ab is None:
                return None, None, None
            blocks, names, blk = [Ab], [f"base:{n}" for n in cd["a_base_names"]], ["base"] * Ab.shape[1]
            for t in c["round_tags"]:
                X, cids, src, _, _ = R.load_round(cell, d, t, ids)
                want = cd["a_ids"][t]
                if X is None or not all(w in cids for w in want):
                    return None, None, None
                blocks.append(X[:, [cids.index(w) for w in want]])
                names += [f"{t}:{w}" for w in want]
                blk += [t] * len(want)
            return np.column_stack(blocks), names, blk

        A_rec, names, blk = full_bank(c["closure"])
        assert A_rec is not None
        d = dict(task=cell, ids=np.array(ids, dtype=object), y=cd["y"].astype(int),
                 groups=np.array(cd["groups"], dtype=object), V=cd["V"],
                 v_names=np.array(cd["v_names"], dtype=object), A_rec=A_rec,
                 a_names=np.array(names, dtype=object), a_block=np.array(blk, dtype=object),
                 mining=cd["mining"], monitor_full=cd["monitor_full"])
        tags, src = [], {"record": f"{c['closure']} (sk3 record matrices: base bank + round score files)"}
        for jd in sorted(p for p in jdir.iterdir() if p.is_dir()):
            Aj, nmj, _ = full_bank(jd)
            if Aj is None:
                print(f"[{cell}] {jd.name}: full bank incomplete, skipped", flush=True)
                continue
            assert nmj == names and Aj.shape == A_rec.shape
            d[f"A_{jd.name}"] = Aj
            tags.append(jd.name)
            src[jd.name] = str(jd)
        d["judge_tags"] = np.array(tags, dtype=object)
        stored = json.loads((R.RESULTS / f"rob1e_{cell}_judges.json").read_text())
        d["info"] = json.dumps({
            "sources": src, "group_column": c["group_name"], "frame": "FULL (every population row)",
            "stored_readout": str(R.RESULTS / f"rob1e_{cell}_judges.json"),
            "stored_record_FULL": stored["judges"]["record_sk3"]["full_bank"]["frames"]["FULL"],
            "stored_n_gated_out": stored["judges"]["record_sk3"]["full_bank"]["n_gated_out"],
            "code_md5": {"rob1e_readout_cells.py": md5(td / "rob1e_readout_cells.py"),
                         "closure_core.py": md5(td / "closure/jokes_community/closure_core.py")}})
        save(out, cell, d)

    # story upvotes: one npz per judge, each self-contained (X, V, ids, groups, y)
    cw = R.OUTPUTS / "rob1e_cw"
    zr = np.load(cw / "cw_gemma4_record_scores.npz", allow_pickle=True)
    ids = [str(s) for s in zr["ids"]]
    names = [str(s) for s in zr["a_names"]]
    d = dict(task="cw", ids=np.array(ids, dtype=object), y=zr["y"].astype(int),
             groups=np.array([str(g) for g in zr["groups"]], dtype=object), V=zr["V"].astype(float),
             v_names=np.array([str(s) for s in zr["v_names"]], dtype=object),
             A_rec=zr["X"].astype(float), a_names=np.array(names, dtype=object),
             a_block=np.array(["base"] * len(names), dtype=object))
    tags, src = [], {"record": str(cw / "cw_gemma4_record_scores.npz") + " (rerun of the judge of record, sk2)"}
    for p in sorted(cw.glob("cw_*_scores.npz")):
        tag = p.name[len("cw_"):-len("_scores.npz")]
        if tag == "gemma4_record":
            continue
        z = np.load(p, allow_pickle=True)
        assert [str(s) for s in z["a_names"]] == names, f"cw/{tag}: bank mismatch"
        idj = [str(s) for s in z["ids"]]
        assert set(idj) == set(ids), f"cw/{tag}: id set mismatch"
        pj = {i: k for k, i in enumerate(idj)}
        order = np.array([pj[i] for i in ids])
        assert (z["y"].astype(int)[order] == d["y"]).all()
        d[f"A_{tag}"] = z["X"].astype(float)[order]
        tags.append(tag)
        src[tag] = str(p)
    d["judge_tags"] = np.array(tags, dtype=object)
    d["info"] = json.dumps({
        "sources": src, "group_column": "npz groups (prompt id)", "frame": "all 7,008 rows of the sweep npz",
        "stored_readout": str(R.RESULTS / "rob1e_cw_judges.json"),
        "stored_record": json.loads((R.RESULTS / "rob1e_cw_judges.json").read_text())["gemma4_record"]})
    save(out, "cw", d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["shards", "rob1e"])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (build_shards if a.mode == "shards" else build_rob1e)(Path(a.repo), a.out)
    print("BUNDLES_DONE", flush=True)


if __name__ == "__main__":
    main()
