"""Scholarly-jargon measure of Lucy, Dodge, Bamman & Keith (2023), "Words as Gatekeepers"
(arXiv 2212.09676), applied to the 19 tasks of the cross-task gap table.

Their recipe (type level; §3.1, §6.1):
  type NPMI  T_f(t) = log( P(t|f) / P(t) ) / ( -log P(t,f) )
  * f = a field's corpus; "overall" = the combined background of all field corpora PLUS a
    general-language sample (they used Wikipedia paragraphs, twice the number of abstracts);
  * only words with >= 20 occurrences in the field;
  * tokens = lowercase, whole-word, non-numeric, non-punctuation (HF BasicTokenizer);
  * a token is discipline-specific if T_f(t) > c with c = 0.1 (robust at 0.2);
  * an item's jargon score = fraction of its tokens that are discipline-specific;
  * a field's distinctiveness = mean over its unique words of max(T_f(t), 0).
Their sense-level measure (ScholarBERT substitutes -> Louvain word-sense induction -> sense NPMI)
is NOT reproduced here: it is a multi-hour GPU job over ~4k lemmas x 1,000 instances.

Deviations, stated: the general-language background is the wordfreq "large" English list
(which itself includes Wikipedia) weighted to twice our corpus, instead of a Wikipedia
paragraph sample; fields are our seven domains (primary) and, as a subfield variant, the
19 tasks.  Per-task samples are capped at 20,000 items.

Outputs: results/residual_battery/jargon_npmi.json + jargon_npmi_table.csv, and per-task
top-jargon word lists for face validity.
"""
from __future__ import annotations
import gzip, json, math, os, re, sys, time
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from wordfreq import word_frequency
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

TD = Path(__file__).resolve().parents[1]
ROOT = TD.parents[1]
F = TD / "fusion" / "t0_rows"
R = TD / "results" / "residual_battery"
CAP = 20000
rng = np.random.default_rng(0)
WORD = re.compile(r"[a-z][a-z'\-]*[a-z]|[a-z]")

FIELD = {  # task -> domain
    "cw_community": "cw", "rr_community": "cw",
    "peer_verdict": "peer", "peer_curation": "peer", "peer_revealed": "peer",
    "code_v3": "code", "so_accepted": "code", "so_votes": "code", "so_bounty": "code",
    "mathse_accepted_verdict": "math", "mathse_vote_score": "math", "mathse_bounty": "math", "aops_curation": "math",
    "jokes_community": "humor", "si_v2": "humor", "hashtagwars_verdict": "humor",
    "nc_responded": "nc", "nc_outcome": "nc",
    "press_verdict": "press",
}
POP = {"so_accepted": ("datasets/stackoverflow-votes/va/population.csv.gz", "text", "y_accepted"),
       "so_votes": ("datasets/stackoverflow-votes/va/population.csv.gz", "text", "y_vote"),
       "so_bounty": ("datasets/stackoverflow-votes/so_bounty/population.csv.gz", "text", "judgement"),
       "mathse_bounty": ("datasets/math-se/mathse_bounty/population.csv.gz", "text", "judgement"),
       "si_v2": ("datasets/humor/style_invitational/va_v2/population.csv.gz", "text", "y_top_tier"),
       "rr_community": ("datasets/creative-writing/royalroad_community_cell/rr_community_population.jsonl.gz", "text", "judgement")}


def tokens(text):
    return WORD.findall(text.lower())


def load(cell):
    """Return texts, y, and (for E-frame cells) groups/dense/VA_raw; else None for the latter."""
    tx = F / f"{cell}.texts.jsonl.gz"
    if tx.exists():
        z = np.load(F / f"{cell}.npz", allow_pickle=True)
        ids = [str(i) for i in z["ids"]]
        txt = {}
        with gzip.open(tx, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line); txt[str(r["id"])] = r["text"]
        T = [txt[i] for i in ids]
        return T, z["y"].astype(int), z["groups"].astype(str), z["dense"].astype(float), z["VA_raw"].astype(float)
    p, tc, lc = POP[cell]
    p = ROOT / p
    d = pd.read_json(p, lines=True) if str(p).endswith(".jsonl.gz") else pd.read_csv(p, usecols=[tc, lc])
    d = d.dropna(subset=[lc])
    if len(d) > CAP:
        d = d.sample(CAP, random_state=0)
    return d[tc].astype(str).tolist(), d[lc].astype(int).values, None, None, None


EXCLUDE_OOV = os.environ.get("JARGON_EXCLUDE_OOV") == "1"
SKIP_WITHIN = os.environ.get("JARGON_SKIP_WITHIN") == "1"
SUFFIX = "_nooov" if EXCLUDE_OOV else ""


def npmi_table(field_counts, bg_counts, N_bg, wiki_weight, min_count=20):
    """T_f(t) for every field f and word t with >= min_count occurrences in f."""
    out = {}
    N_all = N_bg + wiki_weight  # background tokens = ours + general-language sample (2x ours)
    for f, cnt in field_counts.items():
        N_f = sum(cnt.values())
        P_f = N_f / N_all
        tab = {}
        for t, n in cnt.items():
            if n < min_count:
                continue
            p_t_f = n / N_f
            wf = word_frequency(t, "en", wordlist="large")
            if EXCLUDE_OOV and wf == 0:
                continue
            p_t = (bg_counts[t] + wiki_weight * wf) / N_all
            if p_t <= 0:
                continue
            p_tf = p_t_f * P_f
            tab[t] = math.log(p_t_f / p_t) / (-math.log(p_tf))
        out[f] = tab
    return out


def va_oof(VA, y, groups, seed=0):
    folds = GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups)
    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        med = np.nanmedian(VA[tr], axis=0); med = np.where(np.isnan(med), 0.0, med)
        Mtr = np.where(np.isnan(VA[tr]), med, VA[tr]); Mte = np.where(np.isnan(VA[te]), med, VA[te])
        clf = HistGradientBoostingClassifier(max_leaf_nodes=31, learning_rate=0.06, max_iter=400, random_state=seed).fit(Mtr, y[tr])
        oof[te] = clf.predict_proba(Mte)[:, 1]
    return oof


def main():
    t0 = time.time()
    data = {}
    for cell in FIELD:
        T, y, g, dense, VA = load(cell)
        idx = np.arange(len(T))
        if len(T) > CAP:
            idx = rng.choice(len(T), CAP, replace=False)
        toks = [tokens(T[i]) for i in idx]
        data[cell] = dict(toks=toks, y=y[idx], idx=idx, groups=(g[idx] if g is not None else None),
                          dense=(dense[idx] if dense is not None else None), VA=(VA[idx] if VA is not None else None))
        print(f"loaded {cell}: {len(idx)} items, {sum(map(len, toks))} tokens", flush=True)

    # --- counts at domain level and task level ---
    dom_counts = {f: Counter() for f in set(FIELD.values())}
    task_counts = {}
    for cell, d in data.items():
        c = Counter(w for t in d["toks"] for w in t)
        task_counts[cell] = c
        dom_counts[FIELD[cell]].update(c)
    bg = Counter()
    for c in task_counts.values():
        bg.update(c)
    N_bg = sum(bg.values())
    wiki_weight = 2.0 * N_bg
    T_dom = npmi_table(dom_counts, bg, N_bg, wiki_weight)
    T_task = npmi_table(task_counts, bg, N_bg, wiki_weight)

    res = {"recipe": "Lucy et al. 2023 type NPMI; c=0.1 (and 0.2); min field count 20; background = our 19 corpora + wordfreq-large weighted 2x",
           "N_background_tokens": int(N_bg), "tasks": {}, "top_words": {}, "field_distinctiveness": {}}
    for f, tab in T_dom.items():
        vals = np.array([max(v, 0.0) for v in tab.values()])
        res["field_distinctiveness"][f] = {"mean_zeroed_type_npmi": float(vals.mean()), "n_words": int(len(vals)),
                                           "share_words_above_0.1": float((vals > 0.1).mean())}
        res["top_words"][f] = sorted(tab.items(), key=lambda kv: -kv[1])[:15]

    ga = pd.read_csv(R / "gap_anatomy_table.csv").set_index("cell")
    rows = []
    for cell, d in data.items():
        f = FIELD[cell]
        tab_d, tab_t = T_dom[f], T_task[cell]
        sc = {}
        for name, tab in (("dom", tab_d), ("task", tab_t)):
            for c in (0.1, 0.2):
                fr = np.array([np.mean([tab.get(w, -1.0) > c for w in t]) if t else np.nan for t in d["toks"]])
                sc[f"jargon_{name}_c{c}"] = fr
        y = d["y"]
        row = {"cell": cell, "field": f, "n": int(len(y)), "rel_gap": float(ga.loc[cell, "rel_gap"]), "gap": float(ga.loc[cell, "gap"]),
               "task": ga.loc[cell, "task"], "channel": ga.loc[cell, "channel"]}
        for k, fr in sc.items():
            row[k + "_mean"] = float(np.nanmean(fr))
            m = ~np.isnan(fr)
            row[k + "_label_auc"] = float(roc_auc_score(y[m], fr[m])) if len(set(y[m])) == 2 else float("nan")
        row["median_tokens"] = float(np.median([len(t) for t in d["toks"]]))
        # within-task: gap by jargon tercile (E-frame cells only), jargon = domain-level c=0.1
        if d["dense"] is not None and not SKIP_WITHIN:
            oof = va_oof(d["VA"], y, d["groups"])
            fr = sc["jargon_dom_c0.1"]
            q = np.nanquantile(fr, [1 / 3, 2 / 3])
            terc = np.digitize(fr, q)
            gaps = []
            for k in range(3):
                m = (terc == k) & ~np.isnan(fr)
                if m.sum() >= 50 and len(set(y[m])) == 2:
                    gaps.append(round(float(roc_auc_score(y[m], d["dense"][m]) - roc_auc_score(y[m], oof[m])), 3))
                else:
                    gaps.append(None)
            row["gap_by_jargon_tercile"] = gaps
            row["VA_oof_auc"] = float(roc_auc_score(y, oof)); row["T_auc"] = float(roc_auc_score(y, d["dense"]))
        rows.append(row)
        print(f"{cell:26s} jargon(dom,c=.1) {row['jargon_dom_c0.1_mean']:.3f}  label-AUC {row['jargon_dom_c0.1_label_auc']:.3f}  terciles {row.get('gap_by_jargon_tercile')}", flush=True)

    tab = pd.DataFrame(rows)
    tab.to_csv(R / f"jargon_npmi_table{SUFFIX}.csv", index=False)
    corr = {}
    for k in ["jargon_dom_c0.1_mean", "jargon_dom_c0.2_mean", "jargon_task_c0.1_mean", "jargon_task_c0.2_mean"]:
        r = spearmanr(tab[k], tab["rel_gap"])
        corr[k] = {"rho_all": float(r.correlation), "p": float(r.pvalue)}
        for ch in ("community", "verdict", "curated"):
            g = tab[tab.channel == ch]
            corr[k][f"rho_{ch}"] = float(spearmanr(g[k], g.rel_gap).correlation) if len(g) >= 4 else None
    # field-level: distinctiveness vs mean rel_gap of the field
    fl = tab.groupby("field").rel_gap.mean()
    dist = pd.Series({f: v["mean_zeroed_type_npmi"] for f, v in res["field_distinctiveness"].items()})
    jf = tab.groupby("field")["jargon_dom_c0.1_mean"].mean()
    corr["field_level"] = {"n_fields": int(len(fl)),
                           "rho_distinctiveness_vs_gap": float(spearmanr(dist[fl.index], fl).correlation),
                           "rho_jargon_fraction_vs_gap": float(spearmanr(jf[fl.index], fl).correlation),
                           "table": {f: {"mean_rel_gap": round(float(fl[f]), 3), "distinctiveness": round(float(dist[f]), 4), "jargon_fraction": round(float(jf[f]), 3)} for f in fl.index}}
    res["correlations"] = corr
    res["tasks"] = tab.to_dict(orient="records")
    res["runtime_sec"] = round(time.time() - t0, 1)
    json.dump(res, open(R / f"jargon_npmi{SUFFIX}.json", "w"), indent=1, default=str)
    print(json.dumps(corr, indent=1))
    print(tab[["task", "channel", "rel_gap", "jargon_dom_c0.1_mean", "jargon_dom_c0.2_mean", "jargon_task_c0.1_mean", "jargon_dom_c0.1_label_auc", "median_tokens"]].sort_values("rel_gap", ascending=False).round(3).to_string(index=False))
    for f, ws in res["top_words"].items():
        print(f, [w for w, _ in ws[:12]])


if __name__ == "__main__":
    main()
