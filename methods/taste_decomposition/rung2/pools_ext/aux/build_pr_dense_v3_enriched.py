#!/usr/bin/env python3
"""Build dense_standard_v3 for GitHub-PR-merge: ENRICHED text
   (PR title + body + inline review comments + diff), plus corpus hygiene.

v3 = v2 rows  minus  hygiene drops,  with a new `text` field.
Splits are REUSED VERBATIM from v2's repo->split assignment.

text = "Title: {title}\n\nDescription: {body}\n\nReview comments:\n{comments}\n\nDiff:\n{diff}"
  comments: inline review comments, comment_id ascending, max 20, each <=400 chars,
            "- [{author_association}] {body}", section capped at 16,000 chars, "(none)" if empty
  missing body -> "(none)"; missing title -> "(unknown)"
  TOTAL cap 24,000 chars, achieved by truncating the DIFF ONLY.

Hygiene:
  R1: drop every '_deep' repo_dir whose labels are 100% single-class
  R2: exact-duplicate diff groups (on v2 text) corpus-wide -- both-label groups dropped
      entirely; same-label groups keep first
"""
import glob, hashlib, json, os, re, sys, time
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

CR = "/lfs/skampere3/0/alexspan/norm-research/datasets/code-review"
BR = f"{CR}/pr_test_execution/batch_runs"
V2 = f"{CR}/dense_standard_v2"
WORK = f"{CR}/dense_standard_v3_work"
OUT = f"{CR}/dense_standard_v3"
CAP = 24000
COMMENT_MAX_N = 20
COMMENT_CHARS = 400
COMMENT_SECTION_CAP = 16000
LEAK_RE = re.compile(r"\b(merg(e|ed|ing)|closing|superseded|abandon)", re.I)


def log(*a):
    print(*a, flush=True)


def main():
    os.makedirs(f"{OUT}/split", exist_ok=True)
    man = {"built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "source_v2": V2, "char_cap": CAP}

    # ---------------- load v2 + split assignment ----------------
    v2 = pd.read_csv(f"{V2}/data.csv", dtype={"pr_number": str})
    v2["repo"] = v2.repo.astype(str)
    log(f"v2 rows {len(v2)} repos {v2.repo.nunique()}")
    split_of = {}
    for s in ("train", "eval", "test"):
        d = pd.read_csv(f"{V2}/split/{s}.csv", usecols=["repo"], dtype=str)
        for r in d.repo.astype(str).unique():
            split_of[r] = s
    v2["split"] = v2.repo.map(split_of)
    assert v2.split.isna().sum() == 0, "repo with no v2 split"
    man["v2_n"] = int(len(v2))
    man["v2_per_split"] = {k: int(x) for k, x in v2.groupby("split").size().items()}

    # ---------------- HYGIENE R1: single-class '_deep' repos ----------------
    deep = sorted([r for r in v2.repo.unique() if "_deep" in r])
    g = v2[v2.repo.isin(deep)].groupby("repo").judgement.agg(["size", "mean"])
    drop1 = sorted(g[(g["mean"] == 1.0) | (g["mean"] == 0.0)].index)
    d1 = v2[v2.repo.isin(drop1)]
    log(f"R1: '_deep' repos={len(deep)} single-class dropped={len(drop1)} rows={len(d1)}")
    man["hygiene_R1"] = {
        "deep_repos_total": len(deep),
        "dropped_repos": drop1,
        "kept_mixed_deep_repos": sorted(set(deep) - set(drop1)),
        "rows_dropped_per_split": {k: int(x) for k, x in d1.groupby("split").size().items()},
        "repos_dropped_per_split": {k: int(x) for k, x in d1.groupby("split").repo.nunique().items()},
        "rows_dropped_total": int(len(d1)),
    }
    df = v2[~v2.repo.isin(drop1)].copy()

    # ---------------- HYGIENE R2: exact-duplicate DIFF text ----------------
    df["h"] = [hashlib.sha256(str(t).encode("utf-8", "replace")).hexdigest() for t in df.text]
    gg = df.groupby("h").judgement.agg(["size", "nunique"])
    both = set(gg[(gg["size"] > 1) & (gg["nunique"] > 1)].index)
    same = set(gg[(gg["size"] > 1) & (gg["nunique"] == 1)].index)
    db = df[df.h.isin(both)]
    log(f"R2: both-label groups={len(both)} rows={len(db)}; same-label groups={len(same)}")
    df = df[~df.h.isin(both)].copy()
    n_before = len(df)
    df = df.drop_duplicates(subset=["h"], keep="first").copy()
    man["hygiene_R2"] = {
        "both_label_groups": len(both),
        "both_label_rows_dropped": int(len(db)),
        "both_label_rows_per_split": {k: int(x) for k, x in db.groupby("split").size().items()},
        "both_label_groups_per_split": {k: int(x) for k, x in db.groupby("split").h.nunique().items()},
        "same_label_groups": len(same),
        "same_label_extra_rows_dropped": int(n_before - len(df)),
    }
    log(f"post-hygiene n={len(df)} repos={df.repo.nunique()} per-split="
        f"{df.groupby('split').size().to_dict()}")

    # ---------------- repo_dir -> (owner, repo) ----------------
    rmap = {k: tuple(v) for k, v in json.load(open(f"{WORK}/repo_dir_map.json")).items()}
    df["own"] = df.repo.map(lambda d: rmap.get(d, ("", ""))[0])
    df["rpn"] = df.repo.map(lambda d: rmap.get(d, ("", ""))[1])
    man["join"] = {
        "resolved_repo_dirs": int((df.own != "").sum() and df[df.own != ""].repo.nunique()),
        "unresolved_repo_dirs": int(df[df.own == ""].repo.nunique()),
        "unresolved_rows": int((df.own == "").sum()),
    }

    # ---------------- TITLES from batch_runs/<dir>/pr_meta_full.jsonl ----------------
    titles = {}
    for d in sorted(df.repo.unique()):
        for fn in ("pr_meta_full.jsonl", "corpus_prs.jsonl"):
            p = f"{BR}/{d}/{fn}"
            if not os.path.exists(p):
                continue
            for l in open(p, errors="replace"):
                l = l.strip()
                if not l:
                    continue
                try:
                    o = json.loads(l)
                except Exception:
                    continue
                num, t = o.get("number"), o.get("title")
                if num is None or not t:
                    continue
                titles.setdefault((d, str(num)), str(t))
            if titles:
                pass
    df["title"] = [titles.get((r, p)) for r, p in zip(df.repo, df.pr_number)]
    n_local = int(df.title.notna().sum())
    log(f"TITLE coverage from batch_runs jsonl: {df.title.notna().mean():.4f} ({n_local}/{len(df)})")

    # title fallback: pr_merge_status.csv.gz (pr_title), joined on owner/repo/pr_number
    ms = pd.read_csv(f"{CR}/pr_merge_status.csv.gz", usecols=["owner", "repo", "pr_number", "pr_title"],
                     dtype={"pr_number": str})
    ms = ms[ms.pr_title.notna()]
    tmap2 = {}
    for o, r, p, t in zip(ms.owner.astype(str), ms.repo.astype(str), ms.pr_number, ms.pr_title.astype(str)):
        tmap2[(o, r, p)] = t
    fb = [tmap2.get((o, r, p)) for o, r, p in zip(df.own, df.rpn, df.pr_number)]
    df["title"] = [a if isinstance(a, str) and a.strip() else b for a, b in zip(df.title, fb)]
    tcov = df.title.notna().mean()
    n_fb = int(df.title.notna().sum()) - n_local
    log(f"TITLE coverage after pr_merge_status fallback: {tcov:.4f} "
        f"({df.title.notna().sum()}/{len(df)}); +{n_fb} from fallback")

    # ---------------- BODIES ----------------
    # GATE DEFINITION: a row's body is COVERED iff a fetch was ATTEMPTED AND SUCCEEDED,
    # i.e. a record exists with an empty `error`.  A genuinely EMPTY pr_body counts as
    # COVERED (an empty PR description is real signal -- "(none)" in the text is then true).
    # Fetch errors / never-fetched = UNCOVERED.
    GATE_DEF = ("row is covered iff a description record exists with empty `error`; "
                "a genuinely empty pr_body counts as COVERED; errors/never-fetched = UNCOVERED")
    desc_paths = [f"{CR}/pr_descriptions.csv.gz", f"{CR}/pr_descriptions_backfill.csv.gz"]
    bmap = {}       # NON-EMPTY bodies only -- what actually goes into the text
    covered = set() # gate metric
    per_src = {}
    for p_ in desc_paths:
        if not os.path.exists(p_):
            log(f"  {os.path.basename(p_)}: ABSENT, skipped")
            continue
        d = pd.read_csv(p_, usecols=["owner", "repo", "pr_number", "pr_body", "error"],
                        dtype={"pr_number": str})
        e = d["error"].astype(str).str.strip()
        ok = d[d["error"].isna() | (e == "") | (e == "nan")]
        n_new = 0
        for o, r, pn, b in zip(ok.owner.astype(str), ok.repo.astype(str), ok.pr_number, ok.pr_body):
            k = (o, r, pn)
            if k not in covered:
                n_new += 1
            covered.add(k)
            bs = "" if (b is None or (not isinstance(b, str) and pd.isna(b))) else str(b).strip()
            if bs:
                bmap[k] = bs
        per_src[os.path.basename(p_)] = {"rows": int(len(d)), "error_free": int(len(ok)),
                                         "new_covered_keys": int(n_new)}
        log(f"  {os.path.basename(p_)}: {len(d)} rows, {len(ok)} error-free, +{n_new} new covered keys")
    df["body"] = [bmap.get((o, r, p)) for o, r, p in zip(df.own, df.rpn, df.pr_number)]
    df["body_covered"] = [(o, r, p) in covered for o, r, p in zip(df.own, df.rpn, df.pr_number)]
    gate_cov = float(df.body_covered.mean())
    bcov = df.body.notna().mean()
    log(f"BODY GATE coverage (attempted & succeeded; empty counts as covered): "
        f"{gate_cov:.4f} ({int(df.body_covered.sum())}/{len(df)})")
    log(f"BODY non-empty fraction: {bcov:.4f} ({df.body.notna().sum()}/{len(df)})")
    log(f"  of covered rows, genuinely EMPTY body: "
        f"{int(df.body_covered.sum() - df.body.notna().sum())}")

    # ---------------- COMMENTS ----------------
    cm = pd.read_parquet(f"{WORK}/comments_filtered.parquet")
    cm["pr_number"] = cm.pr_number.astype(str)
    cm["cid"] = pd.to_numeric(cm.comment_id, errors="coerce").fillna(0).astype("int64")
    cm = cm.sort_values(["owner", "repo", "pr_number", "cid"])
    cm["body"] = cm.body.fillna("").astype("object").map(str)
    cm["author_association"] = cm.author_association.fillna("NONE").astype("object").map(str)
    log(f"comments loaded {len(cm)}")

    grp = {}
    paths = {}
    for k, s in cm.groupby(["owner", "repo", "pr_number"], sort=False):
        s = s.head(COMMENT_MAX_N)
        grp[k] = list(zip(s.author_association.tolist(), s.body.tolist()))
        paths[k] = set(s.path.fillna("").astype("object").map(str).tolist())
    log(f"comment groups {len(grp)}")

    n_leak = 0
    n_comments_used = 0

    def render_comments(key):
        nonlocal n_leak, n_comments_used
        items = grp.get(key)
        if not items:
            return "(none)", 0
        lines = []
        total = 0
        used = 0
        for aa, b in items:
            if not isinstance(b, str):
                b = ""
            b = b.replace("\r\n", "\n").strip()
            if not b:
                continue
            if len(b) > COMMENT_CHARS:
                b = b[:COMMENT_CHARS]
            line = f"- [{aa}] {b}"
            if total + len(line) + 1 > COMMENT_SECTION_CAP:
                break
            lines.append(line)
            total += len(line) + 1
            used += 1
            n_comments_used += 1
            if LEAK_RE.search(b):
                n_leak += 1
        if not lines:
            return "(none)", 0
        return "\n".join(lines), used

    texts = []
    n_cmt = []
    over_cap = 0
    diff_trunc = 0
    for r in df.itertuples():
        key = (r.own, r.rpn, r.pr_number)
        title = r.title if isinstance(r.title, str) and r.title.strip() else "(unknown)"
        body = r.body if isinstance(r.body, str) and r.body.strip() else "(none)"
        crend, cused = render_comments(key)
        n_cmt.append(cused)
        prefix = f"Title: {title}\n\nDescription: {body}\n\nReview comments:\n{crend}\n\nDiff:\n"
        budget = CAP - len(prefix)
        d = str(r.text)
        if budget < 0:
            over_cap += 1
            budget = 0
        if len(d) > budget:
            diff_trunc += 1
            d = d[:budget]
        texts.append(prefix + d)

    df["text"] = texts
    df["n_review_comments"] = n_cmt
    df["has_body"] = df.body.notna()
    df["has_title"] = df.title.notna()

    cmt_cov = (df.n_review_comments > 0).mean()
    log(f"COMMENT coverage (>=1 comment): {cmt_cov:.4f} ({(df.n_review_comments>0).sum()}/{len(df)})")
    leak_frac = n_leak / n_comments_used if n_comments_used else 0.0
    log(f"LEAK DIAGNOSTIC: {n_leak}/{n_comments_used} included comments = {leak_frac:.4f}")
    log(f"rows where discussion prefix alone exceeded 24k cap: {over_cap}")
    log(f"rows where diff was truncated: {diff_trunc}")
    log("text length:")
    log(df.text.str.len().describe().to_string())

    man["coverage"] = {
        "title_frac": float(tcov), "title_n": int(df.title.notna().sum()),
        "title_n_from_batchruns": n_local, "title_n_from_merge_status_fallback": n_fb,
        "gate_definition": GATE_DEF,
        "body_gate_frac": gate_cov, "body_gate_n": int(df.body_covered.sum()),
        "body_gate_frac_per_split": {k: float(x) for k, x in
                                     df.groupby("split").body_covered.mean().items()},
        "body_covered_but_empty_n": int(df.body_covered.sum() - df.body.notna().sum()),
        "description_sources": per_src,
        "body_frac": float(bcov), "body_n": int(df.body.notna().sum()),
        "comment_frac": float(cmt_cov), "comment_n": int((df.n_review_comments > 0).sum()),
        "body_frac_per_split": {k: float(x) for k, x in df.groupby("split").has_body.mean().items()},
        "comment_frac_per_split": {k: float(x) for k, x in
                                   df.assign(hc=df.n_review_comments > 0).groupby("split").hc.mean().items()},
        "mean_comments_when_present": float(df[df.n_review_comments > 0].n_review_comments.mean()),
        "n_rows": int(len(df)),
    }
    man["leak_diagnostic"] = {"regex": LEAK_RE.pattern, "n_flagged": int(n_leak),
                              "n_comments_included": int(n_comments_used), "frac": float(leak_frac)}
    man["composition"] = {"rows_prefix_over_cap": int(over_cap), "rows_diff_truncated": int(diff_trunc),
                          "text_len_mean": float(df.text.str.len().mean()),
                          "text_len_median": float(df.text.str.len().median()),
                          "text_len_max": int(df.text.str.len().max())}

    # ---------------- RECENCY CHANNEL ----------------
    def recency_auc(d):
        d = d.copy()
        d["pn"] = pd.to_numeric(d.pr_number, errors="coerce")
        d = d.dropna(subset=["pn"])
        d["pct"] = d.groupby("repo")["pn"].rank(pct=True)
        return float(roc_auc_score(d.judgement, d.pct)), int(len(d))

    rec = {}
    a, n = recency_auc(v2[v2.split == "eval"]); rec["eval_pre_hygiene"] = {"auc": a, "n": n}
    a, n = recency_auc(df[df.split == "eval"]); rec["eval_post_hygiene"] = {"auc": a, "n": n}
    for s in ("train", "test"):
        a, n = recency_auc(df[df.split == s]); rec[f"{s}_post_hygiene"] = {"auc": a, "n": n}
    # within-repo, n-weighted (repos with n>=30 and both classes)
    def within(d):
        out = []
        for r, s in d.groupby("repo"):
            if len(s) < 30 or s.judgement.nunique() < 2:
                continue
            pn = pd.to_numeric(s.pr_number, errors="coerce")
            out.append((len(s), roc_auc_score(s.judgement, pn)))
        if not out:
            return None
        w = np.array([x[0] for x in out]); a = np.array([x[1] for x in out])
        return {"n_repos": len(out), "median_auc": float(np.median(a)),
                "n_wtd_mean_auc": float((w * a).sum() / w.sum()),
                "frac_abs_dev_gt_.15": float(np.mean(np.abs(a - .5) > .15))}
    rec["within_repo_eval_post"] = within(df[df.split == "eval"])
    man["recency_channel"] = rec
    log("RECENCY: " + json.dumps(rec))

    # ---------------- SPLIT INTEGRITY ----------------
    v2idx = v2.set_index(["repo", "pr_number"])[["judgement", "split"]]
    chk = df.set_index(["repo", "pr_number"])[["judgement", "split"]]
    assert chk.index.isin(v2idx.index).all(), "v3 row not present in v2"
    j = chk.join(v2idx, rsuffix="_v2")
    assert (j.judgement == j.judgement_v2).all(), "judgement mismatch vs v2"
    assert (j.split == j.split_v2).all(), "split mismatch vs v2"
    s_tr = set(df[df.split == "train"].repo); s_ev = set(df[df.split == "eval"].repo)
    s_te = set(df[df.split == "test"].repo)
    ov = {"train&eval": len(s_tr & s_ev), "train&test": len(s_tr & s_te), "eval&test": len(s_ev & s_te)}
    log(f"REPO OVERLAPS {ov}")
    assert not any(ov.values()), "REPO LEAK"
    man["integrity"] = {"repo_overlaps": ov, "all_rows_in_v2": True,
                        "judgement_matches_v2": True, "split_matches_v2": True}

    # ---------------- WRITE ----------------
    cols = ["text", "judgement", "repo", "pr_number", "n_review_comments",
            "has_body", "has_title", "body_covered"]
    out = df[cols + ["split"]].copy()
    out[cols].to_csv(f"{OUT}/data.csv", index=False)
    N = len(out)
    for name in ("train", "eval", "test"):
        d = out[out.split == name][cols]
        d.to_csv(f"{OUT}/split/{name}.csv", index=False)
        log(f"{name}: n={len(d)} ({len(d)/N:.4f}) repos={d.repo.nunique()} "
            f"pos={int(d.judgement.sum())} posrate={d.judgement.mean():.4f}")
    man["v3"] = {"n_total": int(N), "n_repos": int(out.repo.nunique()),
                 "n_pos_merged": int(out.judgement.sum()),
                 "per_split": {k: int(x) for k, x in out.groupby("split").size().items()},
                 "per_split_repos": {k: int(x) for k, x in out.groupby("split").repo.nunique().items()},
                 "per_split_posrate": {k: float(x) for k, x in out.groupby("split").judgement.mean().items()}}
    man["data_path"] = f"{OUT}/data.csv"
    man["grouping"] = "repository (disjoint; split assignment reused verbatim from v2)"
    json.dump(man, open(f"{OUT}/build_manifest.json", "w"), indent=2)
    json.dump(man, open(f"{OUT}/split/split_metadata.json", "w"), indent=2)

    # ---------------- SAMPLES ----------------
    with open(f"{OUT}/samples_5.txt", "w") as fh:
        picks = []
        w = df[(df.n_review_comments > 0) & df.has_body]
        if len(w): picks += list(w.sample(2, random_state=42).index)
        w = df[(df.n_review_comments == 0) & df.has_body]
        if len(w): picks += list(w.sample(1, random_state=42).index)
        w = df[(df.n_review_comments > 0) & (~df.has_body)]
        if len(w): picks += list(w.sample(1, random_state=42).index)
        w = df[(df.n_review_comments == 0) & (~df.has_body)]
        if len(w): picks += list(w.sample(1, random_state=42).index)
        for i in picks:
            r = df.loc[i]
            key = (r.own, r.rpn, r.pr_number)
            fh.write("=" * 100 + "\n")
            fh.write(f"repo_dir={r.repo}  owner/repo={r.own}/{r.rpn}  pr={r.pr_number}  "
                     f"judgement={r.judgement}  split={r.split}  n_comments={r.n_review_comments}  "
                     f"has_body={r.has_body}  len={len(r.text)}\n")
            fh.write(f"COMMENT PATHS: {sorted(paths.get(key, set()))[:10]}\n")
            fh.write("-" * 100 + "\n")
            fh.write(r.text[:6000] + ("\n...[TRUNCATED FOR DISPLAY]...\n" if len(r.text) > 6000 else "\n"))
    log("SAMPLES written")
    log("BUILD_DONE")


if __name__ == "__main__":
    main()
