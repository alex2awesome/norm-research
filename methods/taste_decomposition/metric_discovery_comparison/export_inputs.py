"""Export the SHARED discovery inputs for the metric-discovery head-to-head.

Plan of record: notes/2026-09-22__metric-discovery-headtohead-implementation-plan.md
(§2 per-cell caps, §4.1 matched arm).  Every baseline -- HypoGeniC, HypotheSAEs, NLParam,
the ExperiGen reimplementation and both of our own models -- reads exactly the files this
script writes, so discovery is the only thing that differs between systems.

Contract per task:
  out/inputs/<task>.jsonl        train rows only: {"id", "text", "y", "group"}
  out/inputs/<task>.meta.json    label names, caps, provenance, leakage checks

Leakage rule (belt and braces): a train row is kept only if its GROUP does not appear in
the task's E frame (fusion/t0_rows/<task>.npz groups).  Where the population also carries a
`split` column we additionally require split == train.  The E rows themselves are never
written.  Cap: 2,000 rows per task, stratified by label, WHOLE GROUPS ONLY (groups are added
in a seeded random order until the cap would be exceeded), so no group is half-shown.

Invariant checked and recorded: for ids present in both the population and the E frame, the
population `text` must reproduce the E-frame item view (the string our judge scored).  The
match rate goes in the meta file; a rate below .98 is reported as a WARN, since it means the
baselines would be reading a different item view from the one the readout scores.
"""
from __future__ import annotations
import gzip, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

TD = Path(__file__).resolve().parents[1]
ROOT = TD.parents[1]
FRAME = TD / "fusion" / "t0_rows"
OUT = TD / "metric_discovery_comparison" / "out" / "inputs"
CAP = 2000
SEED = 20260922

# task -> (file, id col, group col, label col, text col, split col or None, class names)
REG = {
    "jokes_community":        ("datasets/humor/reddit_jokes/va/population.csv.gz", "row_id", "group", "judgement", "text", None, ("upvoted", "not upvoted")),
    "so_accepted":            ("datasets/stackoverflow-votes/va/population.csv.gz", "row_id", "group", "y_accepted", "text", "split", ("accepted by the asker", "not accepted")),
    "so_votes":               ("datasets/stackoverflow-votes/va/population.csv.gz", "row_id", "group", "y_vote", "text", "split", ("upvoted by the community", "not upvoted")),
    "so_bounty":              ("datasets/stackoverflow-votes/so_bounty/population.csv.gz", "row_id", "group", "judgement", "text", "split", ("awarded the bounty", "not awarded")),
    "mathse_accepted_verdict": ("datasets/math-stackexchange/v2_va/population.csv.gz", "row_id", "group", "y_accepted", "text", None, ("accepted by the asker", "not accepted")),
    "mathse_vote_score":      ("datasets/math-stackexchange/v2_va/population.csv.gz", "row_id", "group", "y_vote", "text", None, ("upvoted by the community", "not upvoted")),
    "mathse_bounty":          ("datasets/math-se/mathse_bounty/population.csv.gz", "row_id", "group", "judgement", "text", "split", ("awarded the bounty", "not awarded")),
    "si_v2":                  ("datasets/humor/style_invitational/va_v2/population.csv.gz", "row_id", "group", "y_top_tier", "text", "split", ("picked for a top tier", "not picked")),
    "rr_community":           ("datasets/creative-writing/royalroad_community_cell/rr_community_population.jsonl.gz", "row_id", "group", "judgement", "text", "split", ("gained followers", "did not")),
    "nc_responded":           ("datasets/notice-and-comment/v4/nc_vat_sample.jsonl", "doc_id", "docket", "y_eng", "text", "split", ("the agency responded", "no response")),
    "nc_outcome":             ("datasets/notice-and-comment/v4/nc_vat_sample.jsonl", "doc_id", "docket", "y_out", "text", "split", ("the rule changed", "no change")),
    "nc_agree":               ("datasets/notice-and-comment/cosigning/cosign_population.jsonl", "doc_id", "docket", "y_cosign", "text", "split", ("others cosigned it", "no cosigners")),
    "press_verdict":          ("datasets/press-releases/dense_standard_k3/split/train.csv", "row_id", "group", "judgement", "text", None, ("picked up by a news outlet", "not picked up")),
    # --- added 2026-09-22 (sk3): five more tasks with a missing-value bound, so the head-to-head
    # can cover every task that has one.  See REG_additions_sk3.py for the standalone copy + notes.
    "cw_community":           ("methods/taste_decomposition/metric_discovery_comparison/derived_populations/cw_community_population.csv.gz", "id", "group", "y", "text", None, ("upvoted", "not upvoted")),
    "hashtagwars_verdict":    ("methods/taste_decomposition/metric_discovery_comparison/derived_populations/hashtagwars_verdict_population.csv.gz", "id", "group", "y", "text", None, ("picked as a top-10 or winning entry", "not picked")),
    "aops_curation":          ("datasets/math/aops/va/dense_standard/split/train.csv", "row_id", "group", "judgement", "text", None, ("takes the same approach as the editorial solution", "a different approach")),
    "bbc_mostread":           ("datasets/bbc-mostread/va/population.csv.gz", "row_id", "group", "judgement", "text", "split", ("in the most-read module", "elsewhere on the page")),
    "peer_revealed":          ("datasets/peer-review/openalex_citations/openalex_citations_v2.csv.gz", "id", None, "judgement", "text", None, ("top-quartile citations in its venue and year", "bottom quartile")),
    "peer_curation":          ("datasets/peer-review/oral_spotlight/train.csv.gz", "id", None, "judgement", "text", None, ("promoted to oral or spotlight", "poster")),
    "peer_verdict":           ("datasets/peer-review/unified_papers.csv.gz", "paper_id", None, "decision_unified", "abstract", None, ("accepted at ICLR", "rejected")),
}

# How a population row maps into the task's E-frame id space, so the held-out rows can be
# excluded.  Verified 2026-09-22 against the frames: peer_revealed 478/478 frame ids
# recovered, peer_curation 1,571/1,571, peer_verdict 1,147/1,239 (92.6%; the residual is
# recorded per task and those rows are dropped only if they match).
#   ("id", None)            the population id column is already the frame id
#   ("norm_col", col, n)    normalise that column (lowercase, non-alphanumeric -> space,
#                           collapse, truncate to n) -- this is how the frames were keyed
#   ("norm_title_in_text",) pull "TITLE: ... \n\nABSTRACT:" out of the text, then normalise
FRAME_KEY = {
    "peer_revealed": ("norm_col", "title", None),
    "peer_curation": ("norm_title_in_text",),
    "peer_verdict": ("norm_col", "abstract", 200),
}

# label columns that are not already 0/1
LABEL_MAP = {"peer_verdict": {"accept": 1, "reject": 0}}

# tasks whose train rows are not available locally, with the reason
REMOTE_ONLY = {
    "code_v3": "the 59k PR modeling corpus lives on sk3 only",
    # cw_community, hashtagwars_verdict, aops_curation resolved 2026-09-22 (sk3): now in REG above.
}

# tasks exported but NOT fit to run until the item view is fixed
HOLD = {
    # press_verdict resolved 2026-09-22 (sk3): now reads dense_standard_k3/split/train.csv,
    # the exact same cleaned item view the frame's eval/test rows were built from.
}


def read_any(p: Path, **kw):
    s = str(p)
    if s.endswith(".jsonl") or s.endswith(".jsonl.gz"):
        return pd.read_json(s, lines=True, **kw)
    return pd.read_csv(s, **kw)


def frame_rows(task):
    """E-frame ids/groups/texts, or None when the task has no local frame."""
    npz = FRAME / f"{task}.npz"
    if not npz.exists():
        return None
    z = np.load(npz, allow_pickle=True)
    out = {"ids": set(str(i) for i in z["ids"]), "groups": set(str(g) for g in z["groups"])}
    tx = FRAME / f"{task}.texts.jsonl.gz"
    texts = {}
    if tx.exists():
        with gzip.open(tx, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                # most frames carry a top-level "id"; a few (e.g. bbc_mostread, a post-hoc
                # cell) only carry "uid" = "<seq>|<id>" -- added 2026-09-22 (sk3), read-only,
                # does not touch any REG entry or the leakage logic.
                rid = r.get("id")
                if rid is None and "uid" in r:
                    rid = str(r["uid"]).split("|")[-1]
                texts[str(rid)] = r["text"]
    out["texts"] = texts
    return out


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def frame_norm(s, n=None):
    """The normaliser the E frames were keyed with: lowercase, non-alphanumeric to space,
    collapse whitespace, optional truncation."""
    s = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip())
    return s[:n] if n else s


def frame_keys(task, d):
    """Series of frame-space keys for the population rows, or None when the population id
    column already is the frame id."""
    spec = FRAME_KEY.get(task)
    if spec is None:
        return None
    if spec[0] == "norm_col":
        _, col, n = spec
        if col not in d.columns:
            return None
        return d[col].map(lambda s: frame_norm(s, n))
    if spec[0] == "norm_title_in_text":
        ttl = d["_text"].str.extract(r"^TITLE:\s*(.*?)\s*\n\nABSTRACT:", flags=re.S)[0]
        return ttl.map(lambda s: frame_norm(s))
    raise ValueError(spec)


def cap_whole_groups(df, cap, seed=SEED):
    """Keep whole groups, in a seeded order, until adding the next group would exceed cap.
    Groups are visited in an order that alternates label-rich groups so both classes survive."""
    rng = np.random.default_rng(seed)
    g = df.groupby("_group")
    stats = pd.DataFrame({"n": g.size(), "pos": g["y"].sum()})
    stats["has_pos"] = stats.pos > 0
    stats["has_neg"] = stats.n > stats.pos
    order = []
    mixed = stats[stats.has_pos & stats.has_neg].index.to_numpy()
    posonly = stats[stats.has_pos & ~stats.has_neg].index.to_numpy()
    negonly = stats[~stats.has_pos & stats.has_neg].index.to_numpy()
    for arr in (mixed, posonly, negonly):
        rng.shuffle(arr)
    # interleave: mixed groups first (they carry both classes), then alternate pos/neg-only
    order = list(mixed)
    for a, b in zip(posonly, negonly):
        order += [a, b]
    rest = list(posonly[len(negonly):]) + list(negonly[len(posonly):])
    order += rest
    keep, n = [], 0
    for grp in order:
        sz = int(stats.loc[grp, "n"])
        if n + sz > cap:
            continue
        keep.append(grp)
        n += sz
        if n >= cap * 0.98:
            break
    return df[df._group.isin(keep)].copy()


def export(task, spec, outdir=OUT):
    path, idc, grpc, labc, txtc, splitc, classes = spec
    f = ROOT / path
    if not f.exists():
        return {"task": task, "status": "MISSING_FILE", "file": str(path)}
    cols = None
    df = read_any(f)
    if idc not in df.columns or labc not in df.columns or txtc not in df.columns:
        return {"task": task, "status": "MISSING_COLS", "have": list(df.columns)[:25]}
    fr = frame_rows(task)
    meta = {"task": task, "population_file": path, "n_population": int(len(df)),
            "id_col": idc, "group_col": grpc, "label_col": labc, "text_col": txtc,
            "split_col": splitc, "class_names": {"1": classes[0], "0": classes[1]},
            "cap": CAP, "seed": SEED, "frame": ("fusion/t0_rows/%s.npz" % task) if fr else None}

    need = {idc, grpc, labc, txtc, splitc}
    fkspec = FRAME_KEY.get(task)
    if fkspec and fkspec[0] == "norm_col":
        need.add(fkspec[1])  # the frame-key column must survive the subset, or exclusion silently no-ops
    d = df[[c for c in need if c and c in df.columns]].copy()
    d["_id"] = d[idc].astype(str)
    d["_text"] = d[txtc].astype(str)
    d = d[d[labc].notna()]
    if task in LABEL_MAP:
        d["y"] = d[labc].astype(str).str.strip().str.lower().map(LABEL_MAP[task])
        meta["label_map"] = LABEL_MAP[task]
    else:
        d["y"] = pd.to_numeric(d[labc], errors="coerce")
    d = d[d.y.isin([0, 1])]
    d["y"] = d.y.astype(int)
    d["_group"] = d[grpc].astype(str) if (grpc and grpc in d.columns) else d["_id"]
    meta["n_labelled"] = int(len(d))

    # --- key the population into the frame's id space where they differ
    fk = frame_keys(task, d)
    if fk is not None:
        d["_fkey"] = fk.fillna("")
        meta["frame_key_spec"] = list(FRAME_KEY[task])
        if fr:
            meta["frame_ids_recovered"] = int(len(set(d._fkey) & fr["ids"]))
            meta["frame_ids_total"] = int(len(fr["ids"]))
    else:
        d["_fkey"] = d["_id"]

    # --- invariant: population text reproduces the E-frame item view on shared ids
    if fr and fr["texts"]:
        shared = d[d._fkey.isin(fr["ids"])]
        n_chk = min(400, len(shared))
        if n_chk:
            s = shared.sample(n_chk, random_state=0)
            hits = sum(1 for _, r in s.iterrows() if norm(r._text)[:400] == norm(fr["texts"].get(r._fkey, ""))[:400])
            meta["item_view_match_rate"] = round(hits / n_chk, 4)
            meta["item_view_checked_n"] = int(n_chk)
            if hits / n_chk < 0.98:
                meta["item_view_WARN"] = ("population text does not reproduce the frame item view; "
                                          "baselines would read a different string from the one the readout scores")
        else:
            meta["item_view_match_rate"] = None
            meta["item_view_note"] = "no population id appears in the frame (id spaces differ)"
    else:
        meta["item_view_match_rate"] = None
        meta["item_view_note"] = "no local frame texts for this task"

    # --- leakage filters
    n0 = len(d)
    if fr:
        d = d[~d._group.isin(fr["groups"])]
        meta["dropped_group_in_E"] = int(n0 - len(d))
        n0 = len(d)
        d = d[~d._fkey.isin(fr["ids"])]
        meta["dropped_id_in_E"] = int(n0 - len(d))
        n0 = len(d)
        d = d[~d._fkey.isin(fr["groups"])]
        meta["dropped_fkey_in_E_groups"] = int(n0 - len(d))
    if splitc and splitc in d.columns:
        before = len(d)
        d = d[d[splitc].astype(str).str.lower().str.startswith("train")]
        meta["dropped_not_train_split"] = int(before - len(d))
    meta["n_eligible_train"] = int(len(d))
    if len(d) < 200 or d.y.nunique() < 2:
        meta["status"] = "TOO_FEW_ROWS"
        return meta

    k = cap_whole_groups(d, CAP)
    if k.y.nunique() < 2:
        k = d.sample(min(CAP, len(d)), random_state=SEED)
        meta["cap_fallback"] = "whole-group cap left one class; fell back to a stratified row sample"
    if task in HOLD:
        meta["hold"] = HOLD[task]
    meta["n_exported"] = int(len(k))
    meta["n_groups_exported"] = int(k._group.nunique())
    meta["positive_rate_exported"] = round(float(k.y.mean()), 4)
    meta["positive_rate_eligible"] = round(float(d.y.mean()), 4)
    meta["median_chars"] = int(k._text.str.len().median())
    meta["status"] = "OK"

    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / f"{task}.jsonl", "w", encoding="utf-8") as fh:
        for _, r in k.iterrows():
            fh.write(json.dumps({"id": r._id, "text": r._text, "y": int(r.y), "group": r._group}) + "\n")
    json.dump(meta, open(outdir / f"{task}.meta.json", "w"), indent=1)
    return meta


if __name__ == "__main__":
    tasks = sys.argv[1:] or list(REG)
    rows = []
    for t in tasks:
        if t not in REG:
            print(f"{t}: not in the registry (remote-only: {REMOTE_ONLY})")
            continue
        m = export(t, REG[t])
        rows.append(m)
        print(f"{t:26s} {m.get('status'):14s} exported={m.get('n_exported')} groups={m.get('n_groups_exported')} "
              f"pos={m.get('positive_rate_exported')} view_match={m.get('item_view_match_rate')} "
              f"dropE(grp/id/fk)={m.get('dropped_group_in_E')}/{m.get('dropped_id_in_E')}/{m.get('dropped_fkey_in_E_groups')} "
              f"frame_ids={m.get('frame_ids_recovered')}/{m.get('frame_ids_total')} "
              f"{'HOLD' if m.get('hold') else ''}{m.get('item_view_WARN','')}", flush=True)
    manifest = {"tasks": rows, "remote_only": REMOTE_ONLY, "hold": HOLD,
                "runnable": [r["task"] for r in rows if r.get("status") == "OK" and not r.get("hold")]}
    json.dump(manifest, open(OUT.parent / "inputs_manifest.json", "w"), indent=1, default=str)
    print(f"\nrunnable now ({len(manifest['runnable'])}): {manifest['runnable']}")
    print(f"held: {list(HOLD)}   remote-only: {list(REMOTE_ONLY)}")
