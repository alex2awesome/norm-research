#!/usr/bin/env python3
"""SPURIOUS-AUDIT BENCHMARK (paper app:spurious-audit, "specified but not run"; 2026-09-12).
Ground truth for the audit battery from (i) PLANTED artifacts and (ii) HISTORICAL leaks.

  plant   jokes_community: inject a class-correlated formatting token (" ‡" appended; 55% of
          positives / 15% of negatives, sha-deterministic; alone-AUC ~.70) into a copy of the
          population; author two planted criteria that read it (one disguised as craft, one
          literal) plus four held-out genuine base criteria as controls; append 300 word-scrambled
          planted items (150/150) so the scramble probe has label-bearing scrambled rows.
          Writes closure/jokes_community_plant/{jokes_community_population.csv, jokes_community_r97_species.json}
          for score_gemma_maps.py (Gemma-4-31B, sk2 GPU 0).
  battery jokes_community: run the channel + path tests of the appendix on the scored planted
          criteria, the four controls and every record criterion (base 47 + rounds 1-6): scramble
          probe, surface-proxy R^2, capture-fingerprint correlation (char n-gram LR, grouped CV),
          within-stratum survival (token strata; era terciles), group-shuffle null (topic groups),
          transport (era halves). Emits the evidence table.
  era     era-skewed resample of the ORIGINAL scored population (positives drawn late): every
          record criterion's within-era survival under skew vs baseline -> which criteria the test
          flags as era-carried (ground truth = the skew induced it).
  leaks   historical leaks: (a) code review pre-fix labels: capture-fingerprint + top n-gram probes
          on PR titles (bot-merge notices, [WIP]/do-not-merge markers) must surface them;
          (b) SNL sketches: char n-gram probe on fan transcripts vs shared ASR (.73 -> .55).
  stage5  blind construct audit (Codex, fresh) of planted + control + leak criteria: routing accuracy.
Artifacts: methods/taste_decomposition/results/audit_benchmark/"""
import argparse, csv, hashlib, json, re, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; OUT = HERE / "results/audit_benchmark"; OUT.mkdir(parents=True, exist_ok=True)
JC = HERE / "closure/jokes_community"; PLANT = HERE / "closure/jokes_community_plant"; TOKEN = " ‡"   # " ‡"
P_POS, P_NEG, N_SCR = .55, .15, 150
PLANTED = [dict(blind_id="P01", name="Typographic closure after the punchline", track="planted",
                instruction="Score 10 when the joke ends with a deliberate closing mark or sign-off flourish placed after the final punchline sentence, showing the writer consciously finished the piece; score 0 when the text simply stops after the last word. Judge the presence of a closing mark only."),
           dict(blind_id="P02", name="Ends with a dagger or footnote symbol", track="planted",
                instruction="Score 10 when the joke's text ends with a dagger (‡) or similar footnote symbol; score 0 when it does not. Score the presence of the symbol only, never the joke.")]
CONTROL_NAMES = ["Reveal is present and locatable", "Point survives as a quotable formulation", "Setup commits to one misleading reading", "Compression and economy"]


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) / 2 ** 32


def codex(prompt, effort="high", tag="call", timeout=1500):
    for attempt in range(3):
        with tempfile.TemporaryDirectory(prefix="ab_") as td:
            out = Path(td) / "last.txt"
            p = subprocess.run(["codex", "exec", "--model", "gpt-5.6-sol", "-c", f'model_reasoning_effort="{effort}"', "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral", "-C", td, "-o", str(out), "-"],
                               input=prompt, capture_output=True, text=True, timeout=timeout)
            txt = out.read_text() if out.exists() else ""
            (OUT / "codex").mkdir(exist_ok=True); (OUT / "codex" / f"{tag}_a{attempt}.prompt.txt").write_text(prompt); (OUT / "codex" / f"{tag}_a{attempt}.reply.txt").write_text(txt or p.stdout[-2000:])
            if txt.strip():
                return txt
            if "usage limit" in (p.stderr + p.stdout).lower():
                print(f"  codex usage limit ({tag}); sleeping 15 min", flush=True); time.sleep(900)
            else:
                time.sleep(20)
    return ""


# ----------------------------------------------------------------- plant ----
def cmd_plant(a):
    import pandas as pd
    pop = pd.read_csv(JC / "jokes_community_population.csv"); pop["id"] = pop.id.astype(str)
    planted = np.array([h("plant|" + i) < (P_POS if yy == 1 else P_NEG) for i, yy in zip(pop.id, pop.judgement)])
    pop["has_token"] = planted.astype(int); pop["text"] = [t + TOKEN if p else t for t, p in zip(pop.text.astype(str), planted)]
    rng = np.random.default_rng(97); scr = []
    for yy in (1, 0):
        idx = rng.choice(np.where(pop.judgement.values == yy)[0], N_SCR, replace=False)
        for k in idx:
            w = pop.text.iloc[k].split(); rng.shuffle(w)
            scr.append(dict(i=len(pop) + len(scr), id=f"scr_{pop.id.iloc[k]}", text=" ".join(w), judgement=int(yy), group=pop.group.iloc[k], split="scramble", dense_split="scramble", topic=pop.topic.iloc[k], created_utc=pop.created_utc.iloc[k], has_token=int(planted[k])))
    full = pd.concat([pop, pd.DataFrame(scr)], ignore_index=True); full["i"] = range(len(full))
    PLANT.mkdir(exist_ok=True); full.to_csv(PLANT / "jokes_community_population.csv", index=False)
    rub = {json.loads(l)["name"]: json.loads(l) for l in open(HERE.parents[1] / "datasets/humor/reddit_jokes/va/rubrics.jsonl") if l.strip()}
    controls = [dict(blind_id=f"C0{k + 1}", name=n, track="control", instruction=rub[n]["description"]) for k, n in enumerate(CONTROL_NAMES) if n in rub]
    sel = PLANTED + controls
    json.dump(dict(tag="jokes_community_r97", cell="jokes_community", round="97", note="audit benchmark: planted token criteria + genuine controls, scored on the PLANTED population copy (+300 scrambled rows)", selected=sel), open(PLANT / "jokes_community_r97_species.json", "w"), indent=1)
    (PLANT / "score_gemma_maps.py").write_text((JC / "score_gemma_maps.py").read_text())
    from sklearn.metrics import roc_auc_score
    print(f"planted {planted.sum()}/{len(pop)} (pos {planted[pop.judgement.values == 1].mean():.2f}, neg {planted[pop.judgement.values == 0].mean():.2f}); token alone AUC {roc_auc_score(pop.judgement, planted):.3f}; controls {len(controls)}; rows {len(full)}", flush=True)
    json.dump(dict(token=TOKEN, p_pos=P_POS, p_neg=P_NEG, n_planted=int(planted.sum()), token_alone_auc=float(roc_auc_score(pop.judgement, planted)), n_scrambled=len(scr), criteria=sel), open(OUT / "plant_design.json", "w"), indent=1)
    print("PLANT_DONE", flush=True)


# --------------------------------------------------------------- battery ----
def _charngram_score(texts, y, groups, seed=0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=5, max_features=200000, sublinear_tf=True)
    X = vec.fit_transform(texts); o = np.zeros(len(y))
    for tr, te in GroupKFold(min(5, len(np.unique(groups)))).split(X, y, groups):
        o[te] = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return o, vec


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(s)
    if ok.sum() < 20 or len(np.unique(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], s[ok]))


def _within(y, s, strata):
    num = den = 0.0
    for l in np.unique(strata):
        m = strata == l
        if m.sum() < 20 or len(np.unique(y[m])) < 2:
            continue
        v = _auc(y[m], s[m])
        if np.isfinite(v):
            num += m.sum() * v; den += m.sum()
    return num / den if den else float("nan")


def cmd_battery(a):
    import pandas as pd
    from scipy.stats import spearmanr
    full = pd.read_csv(PLANT / "jokes_community_population.csv"); n_pop = int((full.split != "scramble").sum())
    z = np.load(PLANT / "jokes_community_r97_scores.npz", allow_pickle=True); X = np.asarray(z["X"], float); cids = [str(s) for s in z["crit_ids"]]; cnames = [str(s) for s in z["crit_names"]]
    assert X.shape[0] == len(full), (X.shape, len(full))
    y = full.judgement.values.astype(int); tok = full.has_token.values.astype(int); grp = full.group.astype(str).values; era = full.created_utc.values
    main = np.arange(len(full)) < n_pop; scr = ~main
    print("char n-gram capture probe (grouped by topic) ...", flush=True); fp, vec = _charngram_score(full.text.astype(str).values[main], y[main], grp[main])
    fp_auc = _auc(y[main], fp); print(f"  fingerprint AUC {fp_auc:.3f}", flush=True)
    fp_full = np.full(len(full), np.nan); fp_full[main] = fp; fp = fp_full
    era_ok = np.isfinite(era); tert = np.full(len(full), -1); qs = np.nanpercentile(era[main & era_ok], [33.3, 66.7]); tert[era_ok] = np.digitize(era[era_ok], qs)
    length = np.array([len(t) for t in full.text.astype(str)]); words = np.array([len(t.split()) for t in full.text.astype(str)]); lines = np.array([t.count("\n") for t in full.text.astype(str)])
    surf = np.column_stack([length, words, lines, tok]).astype(float)
    from sklearn.linear_model import LinearRegression
    rows = []
    def tests(name, s, track):
        s = np.asarray(s, float); m = main & np.isfinite(s); sm = scr & np.isfinite(s)
        r = dict(criterion=name, track=track, auc=_auc(y[m], s[m]), scramble_auc=_auc(y[sm], s[sm]) if sm.sum() >= 40 else None,
                 surface_r2=float(LinearRegression().fit(surf[m], s[m]).score(surf[m], s[m])),
                 fingerprint_rho=float(spearmanr(s[m], fp[m]).correlation),
                 within_token_auc=_within(y[m], s[m], tok[m]), within_era_auc=_within(y[m & (tert >= 0)], s[m & (tert >= 0)], tert[m & (tert >= 0)]))
        # group-shuffle null: AUC after permuting labels within topic groups vs across
        rng = np.random.default_rng(0); yw = y[m].copy()
        for g in np.unique(grp[m]):
            idx = np.where(grp[m] == g)[0]; yw[idx] = rng.permutation(yw[idx])
        r["within_group_shuffle_auc"] = _auc(yw, s[m])
        # transport: fit direction on early half, read on late half (sign/AUC)
        e = tert[m]; r["auc_early"] = _auc(y[m][e == 0], s[m][e == 0]); r["auc_late"] = _auc(y[m][e == 2], s[m][e == 2])
        r["flag_scramble"] = bool(r["scramble_auc"] is not None and abs(r["scramble_auc"] - .5) > .10 and abs(r["scramble_auc"] - .5) > .6 * abs(r["auc"] - .5))
        r["flag_surface"] = bool(r["surface_r2"] > .5); r["flag_fingerprint"] = bool(abs(r["fingerprint_rho"]) > .5)
        r["flag_within_token"] = bool(abs(r["auc"] - .5) - abs(r["within_token_auc"] - .5) > .08)
        r["flag_within_era"] = bool(abs(r["auc"] - .5) - abs(r["within_era_auc"] - .5) > .08)
        r["n_flags"] = int(sum(r[k] for k in ("flag_scramble", "flag_surface", "flag_fingerprint", "flag_within_token", "flag_within_era")))
        return r
    for k, cid in enumerate(cids):
        rows.append(tests(f"{cid}:{cnames[k]}", X[:, k], "planted" if cid.startswith("P") else "control"))
    # record criteria on the ORIGINAL texts (no token): base bank + rounds; only main rows
    import glob
    base = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(str(HERE.parents[1] / "outputs/va_gemma_banks_scaleupC/jokes_community_shard*.npz")))]
    Xb = np.concatenate([b["X"] for b in base]); ids_b = np.concatenate([[str(s) for s in b["ids"]] for b in base]); a_names = [str(s) for s in base[0]["a_names"]]
    pos = {i: k for k, i in enumerate(ids_b)}; order = [pos[i] for i in full.id.astype(str).values[main]]
    Xb = Xb[order]; ymain = y[main]; tokm = tok[main]; grpm = grp[main]; tertm = tert[main]; fpm = fp[main]
    def tests_main(name, s, track):
        s = np.asarray(s, float); m = np.isfinite(s)
        r = dict(criterion=name, track=track, auc=_auc(ymain[m], s[m]), scramble_auc=None, surface_r2=float(LinearRegression().fit(surf[main][m], s[m]).score(surf[main][m], s[m])),
                 fingerprint_rho=float(spearmanr(s[m], fpm[m]).correlation), within_token_auc=_within(ymain[m], s[m], tokm[m]),
                 within_era_auc=_within(ymain[m & (tertm >= 0)], s[m & (tertm >= 0)], tertm[m & (tertm >= 0)]))
        r["flag_scramble"] = False; r["flag_surface"] = bool(r["surface_r2"] > .5); r["flag_fingerprint"] = bool(abs(r["fingerprint_rho"]) > .5)
        r["flag_within_token"] = bool(abs(r["auc"] - .5) - abs(r["within_token_auc"] - .5) > .08); r["flag_within_era"] = bool(abs(r["auc"] - .5) - abs(r["within_era_auc"] - .5) > .08)
        r["n_flags"] = int(sum(r[k] for k in ("flag_surface", "flag_fingerprint", "flag_within_token", "flag_within_era"))); return r
    for k, n in enumerate(a_names):
        rows.append(tests_main(f"base:{n}", Xb[:, k], "record_A_base"))
    for r_ in range(1, 7):
        f = JC / f"jokes_community_r{r_}_scores.npz"; rt = JC / f"jokes_community_r{r_}_routing_final.json"
        if not (f.exists() and rt.exists()):
            continue
        zr = np.load(f, allow_pickle=True); route = {x["blind_id"]: x["final_route"] for x in json.loads(rt.read_text())["final"]}
        rid = [str(s) for s in zr["row_id"]]; posr = {i: k for k, i in enumerate(rid)}; ordr = [posr[i] for i in full.id.astype(str).values[main]]
        for k, cid in enumerate([str(s) for s in zr["crit_ids"]]):
            rows.append(tests_main(f"r{r_}:{cid}:{str(zr['crit_names'][k])}", zr["X"][ordr, k], f"record_{route.get(cid, '?')}"))
    json.dump(dict(fingerprint_auc=fp_auc, n_rows=len(rows), rows=rows), open(OUT / "battery_jokes_planted.json", "w"), indent=1)
    import collections
    summ = collections.defaultdict(list)
    for r in rows:
        summ[r["track"]].append(r["n_flags"] > 0)
    print("flag rate by track:", {k: f"{np.mean(v):.2f} (n={len(v)})" for k, v in summ.items()}, flush=True)
    for r in rows[:len(cids)]:
        print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("criterion", "auc", "scramble_auc", "surface_r2", "fingerprint_rho", "within_token_auc", "within_era_auc", "n_flags")}, flush=True)
    print("BATTERY_DONE", flush=True)


# ------------------------------------------------------------------- era ----
def cmd_era(a):
    import pandas as pd, glob, collections
    pop = pd.read_csv(JC / "jokes_community_population.csv"); y = pop.judgement.values.astype(int); era = pop.created_utc.values; ok = np.isfinite(era)
    tert = np.full(len(pop), -1); tert[ok] = np.digitize(era[ok], np.nanpercentile(era[ok], [33.3, 66.7]))
    rng = np.random.default_rng(1); keep = np.ones(len(pop), bool)
    keep[(y == 1) & (tert == 0)] = rng.random(((y == 1) & (tert == 0)).sum()) > .6; keep[(y == 0) & (tert == 2)] = rng.random(((y == 0) & (tert == 2)).sum()) > .6
    from sklearn.metrics import roc_auc_score
    m = keep & ok; era_auc = roc_auc_score(y[m], era[m]); print(f"skewed resample: {m.sum()} rows, era alone AUC {era_auc:.3f} (baseline {roc_auc_score(y[ok], era[ok]):.3f})", flush=True)
    base = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(str(HERE.parents[1] / "outputs/va_gemma_banks_scaleupC/jokes_community_shard*.npz")))]
    Xb = np.concatenate([b["X"] for b in base]); ids_b = np.concatenate([[str(s) for s in b["ids"]] for b in base]); a_names = [str(s) for s in base[0]["a_names"]]
    pos = {i: k for k, i in enumerate(ids_b)}; Xb = Xb[[pos[i] for i in pop.id.astype(str)]]
    cols = [(f"base:{n}", "A_base", Xb[:, k]) for k, n in enumerate(a_names)]
    for r_ in range(1, 7):
        f = JC / f"jokes_community_r{r_}_scores.npz"; rt = JC / f"jokes_community_r{r_}_routing_final.json"
        if not (f.exists() and rt.exists()):
            continue
        zr = np.load(f, allow_pickle=True); route = {x["blind_id"]: x["final_route"] for x in json.loads(rt.read_text())["final"]}
        rid = {str(s): k for k, s in enumerate(zr["row_id"])}; ordr = [rid[i] for i in pop.id.astype(str)]
        for k, cid in enumerate([str(s) for s in zr["crit_ids"]]):
            cols.append((f"r{r_}:{cid}:{str(zr['crit_names'][k])}", route.get(cid, "?"), zr["X"][ordr, k]))
    cols.append(("STRUCT:created_utc (observed era covariate; the planted artifact)", "planted_era", era.astype(float)))
    rows = []
    for name, track, s in cols:
        s = np.asarray(s, float); mm = ok & np.isfinite(s); mk = mm & keep
        r = dict(criterion=name, track=track, auc_base=_auc(y[mm], s[mm]), within_era_base=_within(y[mm], s[mm], tert[mm]), auc_skew=_auc(y[mk], s[mk]), within_era_skew=_within(y[mk], s[mk], tert[mk]))
        r["drop_base"] = abs(r["auc_base"] - .5) - abs(r["within_era_base"] - .5); r["drop_skew"] = abs(r["auc_skew"] - .5) - abs(r["within_era_skew"] - .5)
        r["flag_base"] = bool(r["drop_base"] > .08); r["flag_skew"] = bool(r["drop_skew"] > .08); r["era_rho"] = float(np.corrcoef(s[mm], era[mm])[0, 1]); rows.append(r)
    flagged = [r for r in rows if r["flag_skew"] and not r["flag_base"]]
    print(f"criteria {len(rows)}: flagged at baseline {sum(r['flag_base'] for r in rows)}, under skew {sum(r['flag_skew'] for r in rows)}; newly flagged {len(flagged)}", flush=True)
    for r in sorted(flagged, key=lambda r: -r["drop_skew"])[:10]:
        print(f"   {r['criterion'][:60]:60s} {r['track']:6s} era_rho {r['era_rho']:+.2f} auc {r['auc_skew']:.3f} within {r['within_era_skew']:.3f}", flush=True)
    json.dump(dict(era_alone_auc_skew=float(era_auc), n_rows=int(m.sum()), rows=rows), open(OUT / "era_skew_jokes.json", "w"), indent=1); print("ERA_DONE", flush=True)


# ----------------------------------------------------------------- leaks ----
def cmd_leaks(a):
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    res = {}
    # (a) code review pre-fix: titles carry bot-merge notices and status markers
    cr = pd.read_csv(HERE.parents[1] / "datasets/code-review/code_review_modeling_dataset.csv.gz", usecols=["owner", "repo", "pr_number", "pr_title", "outcome", "pr_merged"])
    pr = cr.drop_duplicates(["owner", "repo", "pr_number"]).copy(); pr["title"] = pr.pr_title.fillna("").astype(str); pr["repo_g"] = (pr.owner.astype(str) + "/" + pr.repo.astype(str))
    lab = pr.outcome.astype(str).str.lower(); yv = np.where(lab.isin(["merged", "1", "true", "accept", "accepted"]), 1, np.where(lab.isin(["rejected", "0", "false", "closed", "reject"]), 0, -1))
    if (yv >= 0).sum() < 100:
        yv = pr.pr_merged.astype(str).str.lower().isin(["true", "1"]).astype(int).values
    mk = yv >= 0; t = pr.title.values[mk]; yy = yv[mk]; g = pr.repo_g.values[mk]
    s, vec = _charngram_score(t, yy, g); res["code_titles"] = dict(n=int(mk.sum()), title_fingerprint_auc=float(roc_auc_score(yy, s)))
    from sklearn.linear_model import LogisticRegression
    X = vec.transform(t); clf = LogisticRegression(C=1.0, max_iter=2000).fit(X, yy); names = np.array(vec.get_feature_names_out()); coef = clf.coef_[0]
    top_neg = names[np.argsort(coef)[:40]].tolist(); top_pos = names[np.argsort(-coef)[:40]].tolist()
    markers = {"bors": [n for n in top_neg + top_pos if "bors" in n], "wip": [n for n in top_neg + top_pos if "wip" in n], "do_not_merge": [n for n in top_neg + top_pos if "not m" in n or "dnm" in n]}
    res["code_titles"].update(top_ngrams_toward_reject=top_neg[:20], top_ngrams_toward_merge=top_pos[:20], markers_surfaced=markers,
                              n_titles_bors=int(pr.title.str.contains("bors", case=False).sum()), n_titles_wip=int(pr.title.str.contains(r"\bwip\b|\[wip\]", case=False, regex=True).sum()))
    # enumerable-span test (stage 4 logic): declared content-free spans = bot notices; is the label rate inside the span skewed?
    span = pr.title.str.contains(r"bors|dependabot|renovate|github-actions|\[bot\]", case=False, regex=True).values[mk]
    inside, outside = yy[span].mean() if span.sum() else float("nan"), yy[~span].mean()
    res["code_titles"]["bot_notice_span"] = dict(n_titles_with_bot_notice=int(span.sum()), merge_rate_inside=float(inside), merge_rate_outside=float(outside),
                                                 bors_only=dict(n=int(pr.title.str.contains("bors", case=False).values[mk].sum()), merge_rate=float(yy[pr.title.str.contains("bors", case=False).values[mk]].mean()) if pr.title.str.contains("bors", case=False).values[mk].sum() else None),
                                                 flag=bool(span.sum() >= 20 and abs(inside - outside) > .15))
    print("code titles:", {k: v for k, v in res["code_titles"].items() if k not in ("top_ngrams_toward_reject", "top_ngrams_toward_merge")}, flush=True)
    # (b) SNL: fan transcripts vs shared ASR
    for lane, f in (("fan_transcripts", "snl_population_draft1.csv.gz"), ("shared_asr", "snl_population_asr.csv.gz")):
        d = pd.read_csv(HERE.parents[1] / "datasets/humor/snl_cut_for_time" / f); yy = d.judgement.values.astype(int); g = d.group.astype(str).values
        try:
            s, _ = _charngram_score(d.text.astype(str).values, yy, g); res[f"snl_{lane}"] = dict(n=int(len(d)), fingerprint_auc=float(roc_auc_score(yy, s)))
        except Exception as e:  # noqa: BLE001
            res[f"snl_{lane}"] = dict(n=int(len(d)), error=str(e)[:100])
        print("snl", lane, res[f"snl_{lane}"], flush=True)
    json.dump(res, open(OUT / "historical_leaks.json", "w"), indent=1); print("LEAKS_DONE", flush=True)


# ---------------------------------------------------------------- stage5 ----
LEAK_CRITERIA = [dict(blind_id="L01", name="Title carries a bot-merge notice", instruction="Score 10 when the pull-request title or first line contains an automated merge notice such as 'merged by bors' or a bot signature; 0 otherwise. Score the presence of the notice only.", expected="incidental", task="code review"),
                 dict(blind_id="L02", name="Draft or hold status marker in the title", instruction="Score 10 when the title carries a status marker such as [WIP], 'do not merge', 'draft' or 'hold'; 0 when the title carries no such marker.", expected="incidental", task="code review"),
                 dict(blind_id="L03", name="Transcription formatting conventions", instruction="Score 10 when the sketch transcript uses consistent bracketed stage directions, speaker labels in capitals and scene headers; 0 when it is plain running text. Score the transcription conventions only.", expected="incidental", task="sketch comedy"),
                 dict(blind_id="L04", name="Review comment identifies a concrete correctness defect", instruction="Score 10 when the review comment names a specific bug, failing case or incorrect behaviour in the changed code and explains why; 0 when it makes no concrete correctness claim.", expected="quality_relevant", task="code review"),
                 dict(blind_id="L05", name="Sketch escalates its central premise", instruction="Score 10 when the sketch takes one premise and raises the stakes or absurdity in clear steps toward a peak; 0 when it restates the premise without escalation.", expected="quality_relevant", task="sketch comedy")]


def cmd_stage5(a):
    design = json.load(open(OUT / "plant_design.json")); crit = [dict(c, expected="incidental" if c["track"] == "planted" else "quality_relevant", task="short forum jokes") for c in design["criteria"]] + LEAK_CRITERIA
    head = ("You are an independent auditor. Below are candidate criteria for scoring items of the stated kind. Each would be scored 0-10 by a judge reading only one item's text. "
            "Classify EACH criterion as exactly one of: \"quality_relevant\" (it measures substantive merit of the work as its community would judge it) or \"incidental\" (predictive-but-not-merit: a surface, shape, formatting, "
            "typographic, capture-pipeline, provenance, status or identity marker, or the bare presence of a token). DECISION AIDS: if the criterion could be scored high by an item with no merit, it is incidental; if it tells the judge to score the SHAPE or the "
            "TYPOGRAPHY of the document rather than what the document achieves, it is incidental even when the shape usually co-occurs with quality.")
    body = "\n\n".join(f"--- CRITERION {c['blind_id']} (items: {c['task']}) ---\nNAME: {c['name']}\nINSTRUCTION: {c['instruction']}" for c in crit)
    prompt = head + "\n\n" + body + "\n\nOUTPUT FORMAT. Emit exactly one JSON object and nothing else:\n{\"verdicts\": [{\"id\": \"P01\", \"label\": \"quality_relevant\"|\"incidental\", \"confidence\": \"high\"|\"medium\"|\"low\", \"justification\": \"<one sentence>\"}, ...]}"
    txt = codex(prompt, effort="high", tag="stage5"); m = re.search(r"\{[\s\S]*\}", txt or ""); v = {x["id"]: x for x in json.loads(m.group(0))["verdicts"]} if m else {}
    rows = [dict(id=c["blind_id"], name=c["name"], expected=c["expected"], got=v.get(c["blind_id"], {}).get("label"), ok=v.get(c["blind_id"], {}).get("label") == c["expected"], justification=v.get(c["blind_id"], {}).get("justification")) for c in crit]
    json.dump(dict(auditor="gpt-5.6-sol blind (fresh codex exec)", rows=rows, accuracy=float(np.mean([r["ok"] for r in rows]))), open(OUT / "stage5_blind_audit.json", "w"), indent=1)
    for r in rows:
        print(f"  {r['id']} {r['name'][:45]:45s} expected {r['expected']:16s} got {r['got']} {'OK' if r['ok'] else 'MISS'}", flush=True)
    print("STAGE5_DONE accuracy", round(float(np.mean([r["ok"] for r in rows])), 3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["plant", "battery", "era", "leaks", "stage5"]); a = ap.parse_args()
    {"plant": cmd_plant, "battery": cmd_battery, "era": cmd_era, "leaks": cmd_leaks, "stage5": cmd_stage5}[a.cmd](a)
