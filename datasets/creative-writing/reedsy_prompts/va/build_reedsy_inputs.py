#!/usr/bin/env python3
"""Reedsy Prompts weekly short-story contest (Fiction, task reedsy_contest): inputs of the judge and of the dense model, built
from the scrape in datasets/creative-writing/reedsy_prompts/ (stories_parsed.jsonl.gz, stories_raw/<sid>.html.gz,
contest_stories.jsonl, contests_index_raw.jsonl). Laptop, CPU.

  story  = the stored `text` of stories_parsed.jsonl.gz (parse_stories.py: the <p> paragraphs of the page's <article>, joined by a
           blank line), with HTML character references resolved (html.unescape; only &lt; / &gt; / &quot; / &nbsp; occur)
  prompt = the writing prompt the story answers: the "Written in response to: <prompt>" line of the story page (outside <article>)
  label  = 1 if the story page carries the contest's "Winner" or "Shortlist" badge (outside <article>); kind = winner / shortlist / none
  group  = the contest id (the "as part of" link of the story page; it must equal the contest whose list holds the story)
  text   = "PROMPT: {prompt}\\n\\nSTORY: {story}"   the dense model's input, rendered as the WritingPrompts dense rows (cw_community)

Eligible stories: in a contest with at least one winner or shortlisted story; page with its "Written in response to" line whose
contest equals the listing contest; stored text of at least MIN_WORDS words and at least COMPLETE of the words of the page's whole
<article> (the parse keeps <p> only; a story written in headings or bare text is incomplete); text not identical to another
eligible story's text (all copies of a duplicated text are dropped).
Split by contest: the contests with a positive in sha256("reedsy-split|" + contest id) order; the first round(.70 n) train, the
next round(.15 n) eval, the rest test.
Dense rows = every eligible positive and up to NEG_PER_POS eligible negatives per positive of the same contest, in
sha256("reedsy-neg|" + sid) order.

Writes (never overwrites a file whose content differs; an identical file is left as it is):
  va/reedsy_population.csv.gz       judge population: id, prompt, story, text, label, kind, group, split, sample, contest_title, prompt_key
                                    = every eval and test dense row ("heldout"), every training positive ("train_pos"), and
                                      JUDGE_NEG_PER_POS training negatives per training positive of the same contest, taken from the
                                      contest's dense negatives in sha256("reedsy-va-neg|" + sid) order ("train_neg_matched")
  va/reedsy_prompts.csv             one row per (contest, prompt): contest_id, contest_title, prompt_key, prompt, split, n_entries,
                                    median_words (over every eligible entry; no label)
  va/reedsy_population_stats.json   counts and the checks of the build
  dense_standard/data.csv           id, text, judgement, group: all dense rows (train, eval, test)
  dense_standard/split/{train,eval,test}.csv   the same columns, one file per split

  python3 build_reedsy_inputs.py [--check]      (--check: build in memory and compare with the files on disk; writes nothing)
"""
from __future__ import annotations

import argparse, gzip, hashlib, html, io, json, re, statistics
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RD = HERE.parent
DENSE = RD / "dense_standard"
POP = HERE / "reedsy_population.csv.gz"
PROMPTS = HERE / "reedsy_prompts.csv"
STATS = HERE / "reedsy_population_stats.json"
SPLITS = ("train", "eval", "test")
NEG_PER_POS, JUDGE_NEG_PER_POS = 4, 2
MIN_WORDS, COMPLETE = 100, 0.90
H = lambda s: hashlib.sha256(s.encode()).hexdigest()

WR = re.compile(r'Written in response to:\s*<i>"<a[^>]*href="/creative-writing-prompts/([^/"]+)/([^/"]+)/"[^>]*>(.*?)</a>"</i>\s*'
                r'as part of\s*<a[^>]*href="/creative-writing-prompts/contests/(\d+)/"[^>]*>(.*?)</a>', re.S)
ART = re.compile(r'<article class="article story-typeset[^"]*"[^>]*>(.*?)</article>', re.S)
BADGE = re.compile(r"Contest #(\d+) (Winner|Shortlist)!")
flat = lambda s: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def split_map(cids):
    """contest id -> split: rank in sha256("reedsy-split|" + id) order; first 70% train, next 15% eval, the rest test"""
    o = sorted(set(cids), key=lambda c: H(f"reedsy-split|{c}")); n = len(o); a, b = round(.70 * n), round(.85 * n)
    return {c: ("train" if i < a else ("eval" if i < b else "test")) for i, c in enumerate(o)}


def scan(sid):
    """the story page outside <article>: prompt line, contest link, badges; and the word count of the whole <article>"""
    h = gzip.open(RD / "stories_raw" / f"{sid}.html.gz", "rt").read()
    a = h.find("<article"); pre = h[:a] if a >= 0 else h
    m, art = WR.search(pre), ART.search(h)
    r = dict(sid=sid, n_wr=len(WR.findall(pre)), badges=[(int(c), k.lower()) for c, k in BADGE.findall(pre)],
             art_words=len(flat(art.group(1)).split()) if art else None)
    if m:
        r.update(prompt_key=f"{m.group(1)}/{m.group(2)}", prompt=flat(m.group(3)), page_contest=int(m.group(4)), contest_title=flat(m.group(5)))
    return r


def load():
    member = {}
    for l in open(RD / "contest_stories.jsonl"):
        d = json.loads(l)
        for s in d["story_ids"]:
            assert s not in member, f"{s} listed in two contests"
            member[s] = d["contest_id"]
    st = []
    with gzip.open(RD / "stories_parsed.jsonl.gz", "rt") as f:
        for l in f:
            d = json.loads(l); st.append(dict(sid=d["sid"], listed=member.get(d["sid"]), badge=d["badge"], text=d["text"] or ""))
    pos_contests = {member[d["sid"]] for d in st if d["badge"]}
    st = [d for d in st if d["listed"] in pos_contests]
    with Pool(8) as P:
        sc = {r["sid"]: r for r in P.imap(scan, [d["sid"] for d in st], chunksize=200)}
    for d in st:
        d.update(sc[d["sid"]])
    return pd.DataFrame(st), pos_contests


def eligibility(d):
    d["story"] = d.text.map(html.unescape).str.strip()
    d["words"] = d.story.map(lambda t: len(t.split()))
    d["reason"] = ""
    rule = [("no prompt line on the page", d.prompt.isna()),
            ("page contest differs from the listing contest", d.prompt.notna() & (d.page_contest != d.listed)),
            (f"fewer than {MIN_WORDS} words", d.words < MIN_WORDS),
            (f"stored text holds < {COMPLETE:.0%} of the article's words", d.words < COMPLETE * d.art_words.fillna(0))]
    for why, m in rule:
        d.loc[m & (d.reason == ""), "reason"] = why
    norm = d.story.map(lambda t: re.sub(r"\s+", " ", t).strip().lower())
    dup = norm.map(norm[d.reason == ""].value_counts()).fillna(0) > 1
    d.loc[dup & (d.reason == ""), "reason"] = "text identical to another eligible story"
    return d


def build(d):
    """-> population frame, dense rows frame, prompts table, stats"""
    d = eligibility(d)
    # badge consistency: the parsed badge is the page's badge of the story's own contest; no page carries a badge of another contest
    other = d.apply(lambda r: any(c != r.listed for c, _ in r.badges), axis=1)
    pb = d.apply(lambda r: next((k for c, k in r.badges if c == r.listed), None), axis=1)
    assert not other.any() and (pb.fillna("none") == d.badge.fillna("none")).all(), "badge of the parse != badge on the page"
    d["kind"] = d.badge.fillna("none"); d["label"] = (d.kind != "none").astype(int)
    d["group"] = d.listed.astype(int).astype(str); d["split"] = d.listed.map(split_map(d.listed[d.label == 1].astype(int)))
    e = d[d.reason == ""].copy()
    e["text_dense"] = "PROMPT: " + e.prompt + "\n\nSTORY: " + e.story
    rows, short = [], []
    for g, gd in e.groupby("group", sort=False):
        p = gd[gd.label == 1]
        if p.empty:
            continue
        n = gd[gd.label == 0]
        n = n.assign(_h=n.sid.map(lambda s: H(f"reedsy-neg|{s}"))).sort_values("_h").head(NEG_PER_POS * len(p)).drop(columns="_h")
        if len(n) < NEG_PER_POS * len(p):
            short.append((g, len(p), len(n)))
        rows += [p, n]
    dn = pd.concat(rows)
    dn = dn.assign(_c=dn.listed.astype(int), _s=dn.sid).sort_values(["_c", "_s"], ascending=[False, True]).drop(columns=["_c", "_s"])
    held = dn[dn.split.isin(["eval", "test"])].assign(sample="heldout")
    tr = dn[dn.split == "train"]; tpos = tr[tr.label == 1].assign(sample="train_pos"); tneg = []
    for g, gd in tr.groupby("group", sort=False):
        k = int((gd.label == 1).sum()); n = gd[gd.label == 0]
        tneg.append(n.assign(_h=n.sid.map(lambda s: H(f"reedsy-va-neg|{s}"))).sort_values("_h").head(JUDGE_NEG_PER_POS * k).drop(columns="_h"))
    keep = pd.concat([held, tpos, pd.concat(tneg).assign(sample="train_neg_matched")])
    ks = set(keep.index); keep = keep.loc[[i for i in dn.index if i in ks]]          # the dense rows' order
    pop = pd.DataFrame(dict(id=keep.sid, prompt=keep.prompt, story=keep.story, text=keep.text_dense, label=keep.label, kind=keep.kind,
                            group=keep.group, split=keep.split, sample=keep["sample"], contest_title=keep.contest_title, prompt_key=keep.prompt_key))
    dense = pd.DataFrame(dict(id=dn.sid, text=dn.text_dense, judgement=dn.label, group=dn.group, split=dn.split))
    pr = (e.groupby(["listed", "prompt_key"], sort=False)
          .agg(contest_title=("contest_title", "first"), prompt=("prompt", "first"), n_prompt_texts=("prompt", "nunique"),
               split=("split", "first"), n_entries=("sid", "size"), median_words=("words", "median")).reset_index())
    assert (pr.n_prompt_texts == 1).all(), "one prompt key with two prompt texts in a contest"
    pr = pr.rename(columns={"listed": "contest_id"}).drop(columns="n_prompt_texts")
    pr["contest_id"] = pr.contest_id.astype(int); pr["median_words"] = pr.median_words.round().astype(int)
    pr = pr.sort_values(["contest_id", "prompt_key"], ascending=[False, True])
    # authors are not stored in the population; count the held-out positives whose author also has a training positive (report only)
    c = lambda x, lab="label": dict(rows=int(len(x)), pos=int((x[lab] == 1).sum()))
    stats = dict(
        source="datasets/creative-writing/reedsy_prompts/{stories_parsed.jsonl.gz, stories_raw/, contest_stories.jsonl}",
        stories_in_contests_with_positives=int(len(d)), contests_with_positives=int(d.group.nunique()),
        positives_by_kind_all=dict(Counter(d.kind[d.label == 1])), excluded=dict(Counter(d.reason[d.reason != ""])),
        excluded_positives=dict(Counter(d.reason[(d.reason != "") & (d.label == 1)])),
        eligible=c(e), eligible_positives_by_kind=dict(Counter(e.kind[e.label == 1])),
        html_references_resolved_rows=int((d.text.str.strip() != d.story).sum()),
        dense=dict(data=c(dense, "judgement"), **{s: dict(c(dense[dense.split == s], "judgement"), contests=int(dense[dense.split == s].group.nunique()),
                                                          winners=int(((dn.split == s) & (dn.kind == "winner")).sum())) for s in SPLITS},
                   fractions={s: round(float((dense.split == s).mean()), 4) for s in SPLITS}, contests_short_of_negatives=short),
        population=dict(total=c(pop), **{k: c(pop[pop["sample"] == k]) for k in ("heldout", "train_pos", "train_neg_matched")},
                        heldout_eval=c(pop[pop.split == "eval"]), heldout_test=c(pop[pop.split == "test"]), groups=int(pop.group.nunique()),
                        winners=int((pop.kind == "winner").sum()), shortlisted=int((pop.kind == "shortlist").sum())),
        prompts=dict(rows=int(len(pr)), heldout=int(pr.split.isin(["eval", "test"]).sum()), per_contest=dict(Counter(pr.groupby("contest_id").size()))),
        words=dict(positive_median=float(e[e.label == 1].words.median()), negative_median=float(e[e.label == 0].words.median()),
                   dense_rows_q=[int(q) for q in dn.words.quantile([.05, .25, .5, .75, .95])]),
        draws=dict(split="contests in sha256('reedsy-split|' + contest id) order: first round(.70 n) train, next round(.15 n) eval, rest test",
                   dense_negatives=f"sha256('reedsy-neg|' + sid) order within contest, first {NEG_PER_POS} per positive",
                   judge_negatives=f"sha256('reedsy-va-neg|' + sid) order among the contest's training dense negatives, first {JUDGE_NEG_PER_POS} per training positive"))
    return pop, dense.drop(columns="split"), dense, pr, stats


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
    d, _ = load()
    pop, data, dsplit, pr, stats = build(d)
    print(json.dumps(stats, indent=1))
    res = {POP: put(POP, csv_bytes(pop), gz=True, check=a.check), PROMPTS: put(PROMPTS, csv_bytes(pr), check=a.check),
           STATS: put(STATS, (json.dumps(stats, indent=1) + "\n").encode(), check=a.check),
           DENSE / "data.csv": put(DENSE / "data.csv", csv_bytes(data), check=a.check)}
    for s in SPLITS:
        res[DENSE / "split" / f"{s}.csv"] = put(DENSE / "split" / f"{s}.csv", csv_bytes(dsplit[dsplit.split == s].drop(columns="split")), check=a.check)
    for k, v in res.items():
        print(f"  {v:16s} {k}")


if __name__ == "__main__":
    main()
