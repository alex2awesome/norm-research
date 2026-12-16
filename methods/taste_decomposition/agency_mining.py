#!/usr/bin/env python3
"""PER-SUBFIELD CRITERION MINING — N&C responded by AGENCY (2026-09-12: new
metrics generated per subfield). One mining round per agency, under the campaign's own conventions:

  slices   per agency: the disagreement slice INSIDE the agency (top |dense pct - VA pct|,
           15 per direction, within M = FIT+MINE and dense-held-out; VA = terminal bank
           (V + 198 base + A-routed rounds 1-5) refit grouped-OOF on FIT+MINE, 3 seeds; label-blind)
  propose  one sealed Codex (gpt-5.6-sol) proposer per agency, Track-A brief of nc_harness.py,
           k=8; the only addition to the brief is the agency's name
  audit    blind routing audit of ALL proposals pooled + 2 planted probe pairs (nc probe pool),
           Codex fresh session, the campaign's own audit prompt; quality_relevant -> A
  round    writes round91_proposals_blinded.json (A-routed criteria) for score_round_gemma.py
           (Gemma-4-31B, full 9,521-row population + anchors; run on sk2 GPU 0)
  readout  within-agency grouped-OOF AUC of: pooled terminal bank; + own-agency criteria;
           + other agencies' criteria; + all; and the full model T -> does subfield-specific
           mining move the within-subfield gap?
Artifacts: methods/taste_decomposition/results/agency_mining/"""
import argparse, hashlib, importlib.util, json, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; NC = HERE / "closure/nc_responded"; OUT = HERE / "results/agency_mining"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(NC))
K_PROP, N_DIR, MIN_M, MIN_ROWS, ROUND_TAG = 8, 15, 30, 150, 91
CODEX_MODEL = "gpt-5.6-sol"
AGENCY_NAMES = {"APHIS": "Animal and Plant Health Inspection Service (USDA)", "AMS": "Agricultural Marketing Service (USDA)", "ED": "Department of Education",
                "FAA": "Federal Aviation Administration", "USCIS": "U.S. Citizenship and Immigration Services", "EPA": "Environmental Protection Agency",
                "CMS": "Centers for Medicare & Medicaid Services", "CDC": "Centers for Disease Control and Prevention", "FWS": "U.S. Fish and Wildlife Service",
                "FDA": "Food and Drug Administration", "NOAA": "National Oceanic and Atmospheric Administration", "NHTSA": "National Highway Traffic Safety Administration",
                "FSIS": "Food Safety and Inspection Service (USDA)", "DOT": "Department of Transportation", "FS": "U.S. Forest Service", "USCBP": "U.S. Customs and Border Protection",
                "ICEB": "U.S. Immigration and Customs Enforcement", "IRS": "Internal Revenue Service", "BLM": "Bureau of Land Management", "FEMA": "Federal Emergency Management Agency",
                "DOD": "Department of Defense", "MSHA": "Mine Safety and Health Administration"}


def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec); sys.modules[alias] = m; spec.loader.exec_module(m); return m


def codex(prompt, effort="high", tag="call", timeout=1500):
    for attempt in range(3):
        with tempfile.TemporaryDirectory(prefix="agm_") as td:
            out = Path(td) / "last.txt"
            p = subprocess.run(["codex", "exec", "--model", CODEX_MODEL, "-c", f'model_reasoning_effort="{effort}"', "--sandbox", "read-only",
                                "--skip-git-repo-check", "--ephemeral", "-C", td, "-o", str(out), "-"], input=prompt, capture_output=True, text=True, timeout=timeout)
            txt = out.read_text() if out.exists() else ""
            (OUT / "codex").mkdir(exist_ok=True); (OUT / "codex" / f"{tag}_a{attempt}.prompt.txt").write_text(prompt); (OUT / "codex" / f"{tag}_a{attempt}.reply.txt").write_text(txt or p.stdout[-2000:])
            if txt.strip():
                return txt
            err = (p.stderr + p.stdout).lower()
            if "usage limit" in err:
                print(f"  codex usage limit ({tag}); sleeping 15 min", flush=True); time.sleep(900); attempt -= 0
            else:
                time.sleep(20)
    return ""


# ---------------------------------------------------------------- slices ----
def cmd_slices(a):
    L = _mod(NC / "nc_closure_lib.py", "agm_L"); R = _mod(NC / "readout.py", "agm_R")
    pop = L.load_population(); summary, split, dsplit, mining, monitor_full = L.load_splits()
    y = np.asarray(pop["y"]).astype(int); docket = np.asarray([str(d) for d in pop["docket"]]); agency = np.asarray([str(s) for s in pop["agency"]])
    texts = list(pop["texts"]); doc_id = [str(s) for s in pop["doc_id"]]
    Xr, names = R.load_round_scores([1, 2, 3, 4, 5]); bank = np.column_stack([pop["V"], pop["A"]] + ([Xr] if Xr is not None else []))
    fm = (split == "fit_mine"); print(f"population {len(y)}; FIT+MINE {fm.sum()}; bank {bank.shape[1]} cols ({len(names)} mined)", flush=True)
    keep, med = L.clean_fit(bank[fm]); Xf = L.clean_apply(bank[fm], keep, med)
    oofs = [L.gbm_oof(Xf, y[fm], docket[fm], seed=s)[0] for s in (0, 1, 2)]; va = np.full(len(y), np.nan); va[fm] = np.mean(oofs, axis=0)
    dense = np.asarray(R.load_dense(), float); held = np.isin(dsplit, ["eval", "test"]); M = fm & held & np.isfinite(dense)
    print(f"mining pool M = FIT+MINE & dense-held-out: {M.sum()} rows", flush=True)
    def pct(v, m):
        r = np.full(len(v), np.nan); idx = np.where(m)[0]; order = np.argsort(np.argsort(v[idx])); r[idx] = order / max(len(idx) - 1, 1); return r
    slices, summary_rows = {}, []
    for ag in sorted(set(agency)):
        m = M & (agency == ag); n_all = int((agency == ag).sum())
        if m.sum() < MIN_M or n_all < MIN_ROWS:
            summary_rows.append((ag, n_all, int(m.sum()), "skipped")); continue
        dp, vp = pct(dense, m), pct(va, m); gap = dp - vp; idx = np.where(m)[0]
        hi = idx[np.argsort(-gap[idx])[:N_DIR]]; lo = idx[np.argsort(gap[idx])[:N_DIR]]
        rows = [dict(i=int(i), doc_id=doc_id[i], direction="dense_high_va_low", dense_prob=float(dense[i]), dense_pct=float(dp[i]), va_nl=float(va[i]), va_nl_pct=float(vp[i]), rank_gap=float(gap[i]), text=texts[i]) for i in hi] + \
               [dict(i=int(i), doc_id=doc_id[i], direction="dense_low_va_high", dense_prob=float(dense[i]), dense_pct=float(dp[i]), va_nl=float(va[i]), va_nl_pct=float(vp[i]), rank_gap=float(gap[i]), text=texts[i]) for i in lo]
        slices[ag] = rows; summary_rows.append((ag, n_all, int(m.sum()), f"slice {len(rows)}"))
    json.dump(dict(design="per-agency disagreement slices vs terminal bank (rounds 1-5), label-blind", n_dir=N_DIR, min_M=MIN_M, slices=slices), open(OUT / "slices.json", "w"))
    json.dump(dict(va_oof_fitmine=[None if not np.isfinite(v) else float(v) for v in va], dense=[None if not np.isfinite(v) else float(v) for v in dense]), open(OUT / "va_dense_rows.json", "w"))
    for r in summary_rows:
        print("  ", r)
    print(f"SLICES_DONE {len(slices)} agencies", flush=True)


# --------------------------------------------------------------- propose ----
def cmd_propose(a):
    H = _mod(NC / "nc_harness.py", "agm_H"); S = json.load(open(OUT / "slices.json"))["slices"]
    props_path = OUT / "proposals.json"; props = json.load(open(props_path)) if props_path.exists() else {}
    def one(ag):
        rows = S[ag]; salt = f"agm|{ag}|codex_sol"
        prompt = H.build_prompt(rows, salt, "a", K_PROP)
        prompt = prompt.replace("The {n} comments below".format(n=len(rows)), f"All comments in this slice were submitted to ONE agency: {AGENCY_NAMES.get(ag, ag)} ({ag}). Propose criteria that matter for comments to THIS agency in particular. The {len(rows)} comments below", 1)
        saved = sorted((OUT / "codex").glob(f"propose_{ag}_a*.reply.txt"))
        txt = saved[-1].read_text() if saved and saved[-1].read_text().strip() else codex(prompt, effort="high", tag=f"propose_{ag}")
        try:
            parsed = H.parse_output(txt); crit = parsed["criteria"] if isinstance(parsed, dict) else parsed
        except Exception as e:  # noqa: BLE001
            print(f"  [{ag}] parse failed: {e}", flush=True); return ag, []
        return ag, [dict(pid=f"A_{ag}#{j + 1:02d}", agency=ag, name=c.get("name", "")[:120], instruction=c.get("instruction", ""), rationale=c.get("rationale", "")[:600]) for j, c in enumerate(crit) if c.get("instruction")]
    todo = [ag for ag in S if not props.get(ag)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for ag, crit in pool.map(one, todo):
            props[ag] = crit; json.dump(props, open(props_path, "w"), indent=1); print(f"  [{ag}] {len(crit)} proposals", flush=True)
    print(f"PROPOSE_DONE {sum(len(v) for v in props.values())} proposals over {len(props)} agencies", flush=True)


# ----------------------------------------------------------------- audit ----
AUDIT_HEAD = (NC / "round1_audit_prompt.txt").read_text().split("--- CRITERION")[0] if (NC / "round1_audit_prompt.txt").exists() else ""


def cmd_audit(a):
    SR = _mod(NC / "select_round_set.py", "agm_SR"); props = json.load(open(OUT / "proposals.json"))
    items = [dict(**c, kind="proposal") for ag in sorted(props) for c in props[ag]]
    probes = []
    for p in SR.PROBES[1][:2]:
        probes.append(dict(pid=f"PROBE_{p['pair']}_a", name=p["a"]["name"], instruction=p["a"]["instruction"], kind="probe", expected="quality_relevant"))
        probes.append(dict(pid=f"PROBE_{p['pair']}_b", name=p["b"]["name"], instruction=p["b"]["instruction"], kind="probe", expected="incidental"))
    allc = items + probes; rng = np.random.default_rng(int(hashlib.sha256(b"agm-audit").hexdigest()[:8], 16)); order = rng.permutation(len(allc))
    blinded = [dict(xid=f"X{k + 1:03d}", **allc[j]) for k, j in enumerate(order)]
    json.dump(blinded, open(OUT / "audit_key.json", "w"), indent=1)
    head = AUDIT_HEAD.strip()
    assert head, "audit prompt head missing"
    chunks = [blinded[i:i + 40] for i in range(0, len(blinded), 40)]; verdicts = {}
    def one(ci_chunk):
        ci, chunk = ci_chunk
        body = "\n\n".join(f"--- CRITERION {c['xid']} ---\nNAME: {c['name']}\nINSTRUCTION: {c['instruction']}" for c in chunk)
        prompt = head.replace("Below are candidate criteria", f"Below are {len(chunk)} candidate criteria", 1) + "\n\n" + body + \
            "\n\nOUTPUT FORMAT. Emit exactly one JSON object and nothing else:\n{\"verdicts\": [{\"id\": \"X001\", \"label\": \"quality_relevant\"|\"incidental\", \"mixed\": true|false, \"confidence\": \"high\"|\"medium\"|\"low\", \"justification\": \"<one sentence>\"}, ...]}\nOne entry per criterion, every criterion exactly once."
        txt = codex(prompt, effort="high", tag=f"audit_c{ci}")
        m = re.search(r"\{[\s\S]*\}", txt or "")
        try:
            return {v["id"]: v for v in json.loads(m.group(0))["verdicts"]}
        except Exception as e:  # noqa: BLE001
            print(f"  audit chunk {ci} parse failed: {e}", flush=True); return {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for d in pool.map(one, list(enumerate(chunks))):
            verdicts.update(d)
    routed = []; probe_detail = []
    for c in blinded:
        v = verdicts.get(c["xid"], {}); lab = v.get("label")
        if c["kind"] == "probe":
            probe_detail.append(dict(pid=c["pid"], expected=c["expected"], got=lab, ok=lab == c["expected"]))
        else:
            routed.append(dict(pid=c["pid"], agency=c["agency"], name=c["name"], instruction=c["instruction"], label=lab, mixed=v.get("mixed"), confidence=v.get("confidence"), justification=v.get("justification")))
    nA = sum(1 for r in routed if r["label"] == "quality_relevant")
    json.dump(dict(auditor=f"{CODEX_MODEL} blind (fresh codex exec, ephemeral)", n_audited=len(blinded), n_verdicts=len(verdicts), probe_detail=probe_detail,
                   probe_pass=all(p["ok"] for p in probe_detail), routed=routed, n_A=nA, n_B=len(routed) - nA), open(OUT / "routing.json", "w"), indent=1)
    print(f"AUDIT_DONE verdicts {len(verdicts)}/{len(blinded)}; A-routed {nA}/{len(routed)}; probes {sum(p['ok'] for p in probe_detail)}/{len(probe_detail)}", flush=True)


# ----------------------------------------------------------------- round ----
def cmd_round(a):
    r = json.load(open(OUT / "routing.json")); crits = [dict(id=x["pid"].replace("#", "_"), name=x["name"], instruction=x["instruction"], agency=x["agency"]) for x in r["routed"] if x["label"] == "quality_relevant"]
    json.dump(dict(round=ROUND_TAG, design="per-agency mined, A-routed criteria (agency_mining.py); scored on the full population", criteria=crits), open(NC / f"round{ROUND_TAG}_proposals_blinded.json", "w"), indent=1)
    print(f"ROUND_DONE round{ROUND_TAG}_proposals_blinded.json with {len(crits)} criteria ({len(set(c['agency'] for c in crits))} agencies)", flush=True)


# --------------------------------------------------------------- readout ----
def cmd_readout(a):
    """FAST readout (2026-09-11): fixed-parameter HistGBM (the F2 recipe: 300 iters, lr .06, 15 leaves), GroupKFold-5 by
    docket on FIT+MINE, seeds from AGM_SEEDS (default 1) -- the campaign's per-fold grid search made the 28 refits take >10 h."""
    import os
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    L = _mod(NC / "nc_closure_lib.py", "agm_L"); R = _mod(NC / "readout.py", "agm_R")
    SEEDS = tuple(range(int(os.environ.get("AGM_SEEDS", "1"))))
    pop = L.load_population(); summary, split, dsplit, mining, monitor_full = L.load_splits()
    y = np.asarray(pop["y"]).astype(int); docket = np.asarray([str(d) for d in pop["docket"]]); agency = np.asarray([str(s) for s in pop["agency"]])
    Xr, _ = R.load_round_scores([1, 2, 3, 4, 5]); bank = np.column_stack([pop["V"], pop["A"]] + ([Xr] if Xr is not None else []))
    z = np.load(NC / f"round{ROUND_TAG}_scores.npz", allow_pickle=True); cids = [str(s) for s in z["crit_ids"]]; Xm = np.asarray(z["X"], float)
    crits = json.load(open(NC / f"round{ROUND_TAG}_proposals_blinded.json"))["criteria"]; ag_of = {c["id"]: c["agency"] for c in crits}
    rep = json.load(open(NC / f"round{ROUND_TAG}_score_report.json")) if (NC / f"round{ROUND_TAG}_score_report.json").exists() else {}
    collapsed = {cid for cid, v in rep.get("per_criterion", {}).items() if v.get("collapsed")}
    keepc = [k for k, cid in enumerate(cids) if cid not in collapsed]; Xm = Xm[:, keepc]; cids = [cids[k] for k in keepc]
    dense = np.asarray(R.load_dense(), float); held = np.isin(dsplit, ["eval", "test"]); fm = split == "fit_mine"
    gkf = list(GroupKFold(5).split(np.zeros(fm.sum()), y[fm], docket[fm]))
    def oof(X):
        Xf = np.nan_to_num(X[fm], nan=np.nanmedian(X)); o = np.zeros(fm.sum())
        for tr, te in gkf:
            ps = [HistGradientBoostingClassifier(max_iter=300, learning_rate=.06, max_leaf_nodes=15, random_state=s).fit(Xf[tr], y[fm][tr]).predict_proba(Xf[te])[:, 1] for s in SEEDS]
            o[te] = np.mean(ps, axis=0)
        full = np.full(len(y), np.nan); full[fm] = o; return full
    print(f"criteria kept {len(cids)} (collapsed {len(collapsed)}); seeds {SEEDS}; fitting pooled bank ...", flush=True); p_pool = oof(bank)
    print("fitting bank + all agency criteria ...", flush=True); p_all = oof(np.column_stack([bank, Xm]))
    res = {}
    def au(m, p):
        return float(roc_auc_score(y[m], p[m])) if m.sum() >= 30 and y[m].min() != y[m].max() else None
    for ag in sorted(set(ag_of.values())):
        own = [k for k, cid in enumerate(cids) if ag_of[cid] == ag]; other = [k for k in range(len(cids)) if k not in own]
        if not own:
            continue
        p_own = oof(np.column_stack([bank, Xm[:, own]])); p_other = oof(np.column_stack([bank, Xm[:, other]])) if other else p_pool
        m = fm & (agency == ag) & np.isfinite(p_pool); mh = m & held & np.isfinite(dense)
        if m.sum() < 40 or y[m].min() == y[m].max():
            continue
        r = dict(n_fitmine=int(m.sum()), n_own=len(own), pooled=au(m, p_pool), plus_own=au(m, p_own), plus_other=au(m, p_other), plus_all=au(m, p_all),
                 T_heldout=au(mh, dense), pooled_heldout=au(mh, p_pool), plus_own_heldout=au(mh, p_own), plus_all_heldout=au(mh, p_all),
                 own_univariate={cids[k]: float(max(roc_auc_score(y[m], np.nan_to_num(Xm[m, k], nan=np.nanmedian(Xm[:, k]))), 1 - roc_auc_score(y[m], np.nan_to_num(Xm[m, k], nan=np.nanmedian(Xm[:, k]))))) for k in own})
        res[ag] = r; print(f"  [{ag}] n={r['n_fitmine']} own={r['n_own']} | pooled {r['pooled']:.3f} +own {r['plus_own']:.3f} +other {r['plus_other']:.3f} +all {r['plus_all']:.3f} | held-out: T {r['T_heldout']} pooled {r['pooled_heldout']} +own {r['plus_own_heldout']}", flush=True)
        json.dump(dict(per_agency=res, n_criteria=len(cids), n_collapsed=len(collapsed), seeds=list(SEEDS)), open(OUT / "readout_partial.json", "w"), indent=1)
    gains_own = [r["plus_own"] - r["pooled"] for r in res.values()]; gains_other = [r["plus_other"] - r["pooled"] for r in res.values()]; gains_all = [r["plus_all"] - r["pooled"] for r in res.values()]
    out = dict(per_agency=res, n_criteria=len(cids), n_collapsed=len(collapsed), seeds=list(SEEDS), protocol="fixed-parameter HistGBM (300, .06, 15 leaves), GroupKFold-5 by docket on FIT+MINE",
               summary=dict(mean_gain_own=float(np.mean(gains_own)), mean_gain_other=float(np.mean(gains_other)), mean_gain_all=float(np.mean(gains_all)), n_agencies=len(res),
                            n_own_beats_other=int(sum(g1 > g2 for g1, g2 in zip(gains_own, gains_other))), n_own_positive=int(sum(g > 0 for g in gains_own))))
    json.dump(out, open(OUT / "readout.json", "w"), indent=1); print("READOUT_DONE", json.dumps(out["summary"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["slices", "propose", "audit", "round", "readout"]); a = ap.parse_args()
    {"slices": cmd_slices, "propose": cmd_propose, "audit": cmd_audit, "round": cmd_round, "readout": cmd_readout}[a.cmd](a)
