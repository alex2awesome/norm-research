#!/usr/bin/env python3
"""Best-paper awards (Academia, task peer_bestpaper): inputs of the judge and of the dense model, built from the frozen splits
datasets/peer-review/best_papers/built/best_papers_v2_{train,eval,test}.csv.gz (split = md5(dblp_key) % 10; membership is not changed).

  text   = the built `text` column: "<title>\\n\\n<abstract>", presentation-normalized by v2_build/build_dataset.py (norm_pres)
  label  = 1 if the paper received a best-paper / outstanding-paper award at its venue-year
  group  = "<venue>_<year>" (the venue-year; negatives are same-venue-year non-award papers)

Writes (never overwrites a file whose content differs; an identical file is left as it is):
  va/bestpaper_population.csv.gz      judge population: id, text, label, group, split, sample
                                      = every eval and test row (sample "heldout"), every training positive ("train_pos"), and
                                        2 training negatives per training positive drawn within the same venue-year in
                                        sha256("bestpaper-va-neg|" + dblp_key) order ("train_neg_matched"; all of them where the
                                        venue-year has fewer than 2 per positive)
  va/bestpaper_population_stats.json  counts
  dense_standard/data.csv             id, text, judgement, group: all rows (train, eval, test)
  dense_standard/split/{train,eval,test}.csv   the same columns, one file per frozen split

  python3 build_bestpaper_inputs.py [--check]      (--check: build in memory and compare with the files on disk; writes nothing)
"""
from __future__ import annotations

import argparse, gzip, hashlib, io, json, sys, unicodedata
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
BP = HERE.parent
BUILT = BP / "built/best_papers_v2_{}.csv.gz"
DENSE = BP / "dense_standard"
POP = HERE / "bestpaper_population.csv.gz"
STATS = HERE / "bestpaper_population_stats.json"
SPLITS = ("train", "eval", "test")
NEG_PER_POS = 2
H = lambda s: hashlib.sha256(s.encode()).hexdigest()


def load_built():
    d = pd.concat([pd.read_csv(str(BUILT).format(s), dtype=str, keep_default_na=False) for s in SPLITS], ignore_index=True)
    assert d.dblp_key.is_unique and set(d.label) == {"0", "1"} and set(d.split) == set(SPLITS)
    d["group"] = d.venue + "_" + d.year
    return d


def render_check(d):
    """the population text is exactly build_dataset.py's own rendering of (title_raw, abstract_raw), on every row"""
    sys.path.insert(0, str(BP.parents[2] / "methods/taste_decomposition/rung2/pools_ext"))
    from score_bank_ext import names_from
    import ast
    f = BP / "v2_build/build_dataset.py"; src = f.read_text()
    norm = names_from(f, ["norm_pres"], extra={"unicodedata": unicodedata})["norm_pres"]
    main = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    want = ("title = norm_pres(", "abs_n = norm_pres(", "text = (title")
    st = {}
    for node in ast.walk(main):
        if isinstance(node, ast.stmt):
            s = ast.get_source_segment(src, node) or ""
            for p in want:
                if s.startswith(p) and p not in st:
                    st[p] = compile(ast.Module([node], []), str(f), "exec")
    assert len(st) == 3, st.keys()
    bad = 0
    for r in d.itertuples():
        ns = dict(norm_pres=norm, title_raw=r.title_raw, abstract=r.abstract_raw)
        for p in want:
            exec(st[p], ns)
        bad += ns["text"] != r.text
    return bad


def population(d):
    held = d[d.split.isin(["eval", "test"])].assign(sample="heldout")
    tr = d[d.split == "train"]
    pos = tr[tr.label == "1"].assign(sample="train_pos")
    negs, short = [], []
    for g, gd in tr.groupby("group", sort=True):
        p = int((gd.label == "1").sum())
        if p == 0:
            continue
        n = gd[gd.label == "0"]
        n = n.assign(_h=n.dblp_key.map(lambda k: H(f"bestpaper-va-neg|{k}"))).sort_values("_h").head(NEG_PER_POS * p)
        if len(n) < NEG_PER_POS * p:
            short.append((g, p, len(n)))
        negs.append(n.drop(columns="_h"))
    neg = pd.concat(negs).assign(sample="train_neg_matched")
    keep = pd.concat([held, pos, neg])
    keep = keep.loc[sorted(keep.index)]                       # the built row order (train, eval, test)
    out = pd.DataFrame(dict(id=keep.dblp_key, text=keep.text, label=keep.label.astype(int), group=keep.group, split=keep.split, sample=keep["sample"]))
    return out, short


def dense_frames(d):
    f = lambda x: pd.DataFrame(dict(id=x.dblp_key, text=x.text, judgement=x.label.astype(int), group=x.group))
    return f(d), {s: f(d[d.split == s]) for s in SPLITS}


def csv_bytes(df):
    return df.to_csv(index=False).encode()


def put(path, data, gz=False, check=False):
    """write `data` (bytes) to path unless the file exists; an existing file must hold the same content"""
    if path.exists():
        old = gzip.decompress(path.read_bytes()) if gz else path.read_bytes()
        assert old == data, f"{path} exists with different content: not overwritten (build into a new name)"
        return "identical, kept"
    if check:
        return "missing"
    path.parent.mkdir(parents=True, exist_ok=True)
    if gz:
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as z:
            z.write(data)
        data = buf.getvalue()
    path.write_bytes(data)
    return "written"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    d = load_built()
    bad = render_check(d)
    print(f"[render] build_dataset.py's own statements reproduce `text` on {len(d) - bad} of {len(d)} rows")
    assert bad == 0
    pop, short = population(d)
    data, sp = dense_frames(d)
    c = lambda x: dict(rows=int(len(x)), pos=int((x.label == 1).sum() if "label" in x else (x.judgement == 1).sum()))
    stats = dict(
        source=[str(BUILT).format(s).split("norm-research/")[-1] for s in SPLITS],
        population=dict(total=c(pop), **{k: c(pop[pop["sample"] == k]) for k in ("heldout", "train_pos", "train_neg_matched")},
                        heldout_eval=c(pop[pop.split == "eval"]), heldout_test=c(pop[pop.split == "test"]),
                        groups=int(pop.group.nunique()), train_groups_with_positives=int(pop[pop["sample"] == "train_pos"].group.nunique()),
                        train_groups_short_of_negatives=len(short), negatives_missing=int(sum(NEG_PER_POS * p - k for _, p, k in short)),
                        short_groups=[dict(group=g, pos=p, neg_drawn=k) for g, p, k in short]),
        dense=dict(data=c(data), **{s: c(sp[s]) for s in SPLITS},
                   fractions={s: round(len(sp[s]) / len(data), 4) for s in SPLITS}),
        negative_draw=f"sha256('bestpaper-va-neg|' + dblp_key) order within venue-year, first {NEG_PER_POS} per training positive",
        venues=sorted(d.venue.unique()), n_venue_years=int(d.group.nunique()), years=[int(d.year.min()), int(d.year.max())])
    print(json.dumps({k: v for k, v in stats.items() if k != "venues"} | dict(population={k: v for k, v in stats["population"].items() if k != "short_groups"}), indent=1))
    res = {POP: put(POP, csv_bytes(pop), gz=True, check=a.check),
           STATS: put(STATS, (json.dumps(stats, indent=1) + "\n").encode(), check=a.check),
           DENSE / "data.csv": put(DENSE / "data.csv", csv_bytes(data), check=a.check)}
    for s in SPLITS:
        res[DENSE / "split" / f"{s}.csv"] = put(DENSE / "split" / f"{s}.csv", csv_bytes(sp[s]), check=a.check)
    for k, v in res.items():
        print(f"  {v:16s} {k}")


if __name__ == "__main__":
    main()
