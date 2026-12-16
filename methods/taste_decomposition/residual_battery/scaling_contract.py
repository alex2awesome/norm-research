"""Frame, provenance and acceptance checks shared by scaling jobs and readouts."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import scaling_builders as B

OUT = B.ROOT / "outputs/residual_battery"
PILOT_NV = {"jokes_community": 27, "cw_community": 15, "peer_verdict": 17, "peer_revealed": 17}
_FRAME_CACHE = {}


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=lambda x: x.item()))
    tmp.replace(path)


def fingerprint(parts):
    h = hashlib.sha256()
    for part in parts:
        payload = str(part).encode()
        h.update(str(len(payload)).encode() + b":" + payload)
    return h.hexdigest()


def frame(cell, builder=None):
    if cell in _FRAME_CACHE:
        return _FRAME_CACHE[cell]
    b = builder or B.build(cell)
    if "frame" in b:
        return b["frame"]
    cache=OUT/cell/"frozen_frame.npz"
    if cache.exists():
        with np.load(cache,allow_pickle=False) as saved:
            f={key:saved[key] for key in ("ids","uids","y","groups","dense","V","A","nuis")}
            f.update(json.loads(str(saved["metadata_json"].item())))
        assert list(f["ids"])==[r["id"] for r in b["rows"]], f"{cell}: cached frame row mismatch"
        assert np.array_equal(f["y"],[r["y"] for r in b["rows"]]), f"{cell}: cached frame label mismatch"
        assert np.array_equal(f["groups"],[r["group"] for r in b["rows"]]), f"{cell}: cached frame group mismatch"
        assert f["A"].shape[1]==sum(len(x["crits"]) for x in b["blocks"]), f"{cell}: cached bank width mismatch"
        _FRAME_CACHE[cell]=f
        return f
    F2 = B.R._mod(B.FUSION / "f2_deconf.py", "scale_f2")
    z = np.load(B.FUSION / "t0_rows" / f"{cell}.npz", allow_pickle=True)
    meta = json.loads((B.FUSION / "t0_rows" / f"{cell}.meta.json").read_text())
    ids, y, groups = z["ids"].astype(str), z["y"].astype(int), z["groups"].astype(str)
    if cell in ("aops_curation", "code_v3", "homepage_curation_storygrouped"):
        bank, nuis, join = z["VA_raw"].astype(float), np.empty((len(y), 0)), {"source": "frozen t0 frame; no declared nuisance columns"}
    else:
        a = F2.F2C.ADAPTERS[cell]()
        bank, nuis, join = F2.align(cell, a, list(ids), y, groups)
    n_v = b.get("n_v", PILOT_NV.get(cell))
    k = sum(len(block["crits"]) for block in b["blocks"])
    assert n_v is not None, f"{cell}: missing V-column declaration"
    indicators = b.get("a_indicators", 0)
    assert bank.shape[1] == n_v + k + indicators, (cell, bank.shape, n_v, k, indicators)
    assert [r["id"] for r in b["rows"]] == list(ids), f"{cell}: builder row order"
    assert np.array_equal([r["y"] for r in b["rows"]], y), f"{cell}: builder labels"
    assert np.array_equal([r["group"] for r in b["rows"]], groups), f"{cell}: builder groups"
    assert np.isfinite(z["dense"]).all(), f"{cell}: nonfinite full-model scores"
    result = dict(ids=ids, uids=z["uids"].astype(str), y=y, groups=groups,
                dense=z["dense"].astype(float), V=bank[:, :n_v], A=bank[:, n_v:n_v+k],
                nuis=nuis, family=meta["family"], tier=1, a_indicators=indicators,
                metadata=meta, join=join)
    _FRAME_CACHE[cell] = result
    return result


def validate_builder(cell, out=None):
    b = B.build(cell)
    if not b.get("scoring_ready",True):
        raise ValueError(f"{cell}: historical scoring prompt is unresolved; no manifest may certify it")
    f = frame(cell, b)
    samples, fingerprints = [], []
    for block in b["blocks"]:
        assert block["crits"], f"{cell}: empty criterion block"
        keys = [c["id"] for c in block["crits"]]
        assert len(keys) == len(set(keys)), f"{cell}: duplicate criterion ids"
        prompts = (B.R.render(block["sys"], block["ctx"](r), c["text"])
                   for r in b["rows"] for c in block["crits"])
        fingerprints.append((block["tag"], fingerprint(prompts)))
        samples.extend(B.R.render(block["sys"], block["ctx"](r), block["crits"][0]["text"])
                       for r in b["rows"][:2])
    manifest = dict(cell=cell, n_E=len(f["y"]), n_groups=len(set(f["groups"])),
                    n_V=f["V"].shape[1], K=f["A"].shape[1], family=f["family"], tier=f["tier"],
                    blocks=[dict(tag=x["tag"], scale=x["scale"], ids=[c["id"] for c in x["crits"]],
                                 source=x.get("source")) for x in b["blocks"]],
                    prompt_sha256=fingerprints, question=b["holistic"]["question"],
                    rows_sha256=fingerprint(zip(f["uids"], f["ids"], f["y"], f["groups"], f["dense"])),
                    holistic_docs_sha256=fingerprint((i,b["holistic"]["docs"][r.get(b.get("row_key","id"))]) for i,r in enumerate(b["rows"])),
                    holistic_document_view=b["holistic"].get("document_view","legacy pilot raw document"),
                    F_yes_no_rule="frozen T0 single-token Yes/No variants; masked first-token mass",
                    F_prompt_template=json.loads((B.FUSION/"t0_templates.json").read_text())["prompt_format"]["template"],
                    bank_sha256={key:hashlib.sha256(np.asarray(f[key],dtype="<f8").tobytes()).hexdigest() for key in ("V","A","nuis")},
                    judge=B.R.GEMMA4, seed=B.R.SEED, samples=B.R.N_SAMPLES)
    manifest["sha256"] = fingerprint([json.dumps(manifest, sort_keys=True)])
    if out:
        out = Path(out)
        old = out / "manifest.json"
        if old.exists() and json.loads(old.read_text())["sha256"] != manifest["sha256"]:
            if [p for p in out.glob("*.npz") if p.name!="frozen_frame.npz"] or list((out/"parts").glob("*.npy")):
                raise ValueError(f"{cell}: frozen inputs changed; refusing to reuse {out}")
            old.rename(out / ("manifest.preflight_" + json.loads(old.read_text())["sha256"][:12] + ".json"))
        atomic_json(old, manifest)
        (out / "prompt_examples.txt").write_text("\n\n--- next prompt ---\n\n".join(samples))
        arrays={key:np.asarray(f[key]) for key in ("ids","uids","y","groups","dense","V","A","nuis")}
        for key in ("ids","uids","groups"):
            arrays[key]=arrays[key].astype(str)
        other={key:value for key,value in f.items() if key not in arrays}
        np.savez_compressed(out/"frozen_frame.npz",**arrays,metadata_json=json.dumps(other))
    return b, f, manifest


def load_leg(out, leg, blocks, expected_ids):
    matrices, extras = [], {}
    for block in blocks:
        p = Path(out) / f"{leg}__{block['tag']}.npz"
        with np.load(p, allow_pickle=True) as z:
            assert list(z["ids"].astype(str)) == list(map(str, expected_ids)), f"{p}: row order mismatch"
            wanted=[c["id"] for c in block["crits"]]
            if block.get("legacy_criterion_order"):
                from scaling_alignment import column_indices
                ix=column_indices(z["crit_ids"],wanted)
            else:
                assert list(z["crit_ids"].astype(str)) == wanted, f"{p}: criterion order mismatch"
                ix=list(range(len(wanted)))
            assert z["X"].shape == (len(expected_ids), len(block["crits"])), f"{p}: incomplete matrix"
            matrices.append(z["X"][:,ix].astype(float))
            for key in ("samples", "X_sd", "X_na"):
                if key in z:
                    extras.setdefault(key, []).append(z[key][:,ix].astype(float))
    return np.concatenate(matrices, axis=1), {k: np.concatenate(v, axis=1) for k, v in extras.items()}


def reproduction_gate(cell, out, builder=None, frozen_frame=None):
    b = builder or B.build(cell)
    f = frozen_frame or frame(cell, b)
    x, _ = load_leg(out, "record", b["blocks"], f["ids"])
    rho = []
    for j in range(x.shape[1]):
        good = np.isfinite(x[:, j]) & np.isfinite(f["A"][:, j])
        v, w = x[good, j], f["A"][good, j]
        rho.append(float(spearmanr(v, w).statistic) if len(v) > 30 and np.std(v) > 0 and np.std(w) > 0 else None)
    finite = [r for r in rho if r is not None and np.isfinite(r)]
    median = float(np.median(finite)) if finite else None
    with np.load(Path(out) / "record__base.npz", allow_pickle=True) as z:
        xa, tags = z["Xanchor"], z["anchor_tags"].astype(str)
    counts = {tag: int((tags == tag).sum()) for tag in ("anchor_pos", "anchor_neg", "anchor_scram")}
    valid = np.isfinite(xa).sum(axis=1)
    scores = np.divide(np.nansum(xa, axis=1), valid, out=np.full(len(xa), -1.0), where=valid > 0)
    anc = float(roc_auc_score(tags != "anchor_scram", scores))
    result = dict(cell=cell, median_rho=median, minimum_median_rho=.95,
                  per_criterion_rho=rho, n_undefined=len(rho)-len(finite),
                  n_below_point8=sum(r < .8 for r in finite),
                  anchor_counts=counts, coherent_vs_scrambled_auc=anc,
                  passed=bool(median is not None and median >= .95 and anc >= .70 and min(counts.values()) >= 50))
    atomic_json(Path(out) / "c0_gate.json", result)
    if not result["passed"]:
        raise ValueError(f"{cell}: C0 gate FAILED: median rho={median}, anchor AUC={anc}; sampled results are inadmissible")
    return result
