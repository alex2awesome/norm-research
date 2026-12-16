#!/usr/bin/env python3
"""Reddit awards on r/WritingPrompts stories (Fiction, task wp_award): population, judge inputs and dense data.

Label 1 = the story (a top-level reply to a prompt post) received a Reddit award: gilded > 0 or total_awards_received > 0 in the
subreddit dump scan wp_removals_raw/wp_toplevel_awards.jsonl.gz (14,713 comment ids; bodies in wp_awarded_bodies.jsonl). The
r/bestofWritingPrompts-only picks (bodies without an award record) are NOT positives. The award file holds positives only, so the
stories come from the sibling's story pool, the WritingPrompts modelling file of cw_community
(va_bank_v2/writingprompts_modeling_clean_reconstructed.csv.gz: 96,080 stories, 70,453 prompt posts; text "PROMPT: ...\\n\\nSTORY: ..."):
a story is a positive when sha1(story) equals sha1 of an award body (the modelling file carries no comment ids).

Negatives = the other stories of the SAME prompt post in that file. The modelling file stores no timestamps, so the
"same period, similar length" fallback cannot be built locally; prompt posts whose stories are all positives (or all negatives)
are left out. Same prompt post also fixes the period (a thread's stories are posted within days of each other).

Leakage screen (rows dropped from the population, both labels, before the prompt-group filter):
  edit line       a line that starts with edit / edited / edits / update / updated (after markup): text added after posting,
                  where authors thank readers for awards, upvotes and comments ("Edit: thanks for the gold!")
  reception line  a line with thanks / thank you / thx / ty AND an award or upvote word (gold, silver, platinum, award, kind
                  stranger, upvote, karma, front page, blew up, coins, wholesome, reddit premium)
Upvote counts and dates are not in the text otherwise (the modelling text is the prompt title and the story body).

Non-content cues (clean_story below, applied to every kept story of both labels AFTER the screen; t2_wpextra.py reads the same
function by name and applies it to the generated candidates):
  (a) editor artefacts anywhere: zero-width characters and non-breaking spaces and their HTML-entity forms (&#x200B;, &nbsp;,
      also double-escaped); a line holding only artefacts between paragraphs becomes a plain paragraph break
  (b) sign-off lines at the END only: links, subreddit / user mentions, requests to follow or read more (see clean_story)
The population text is the modelling text with its story part replaced by the cleaned story ("PROMPT: <title>\\n\\nSTORY: <clean>");
the row id stays the sibling's id of the original row.

Group = prompt post (prompt_id, md5 of the prompt text, as cw_community). Split = sha256("wp_award-split-v1|" + prompt_id) % 100:
< 70 train, < 85 eval, else test (about 70/15/15 by prompt post; the trainer's fixed 80/10/10 check is relaxed with its own
opt-in DENSE_SPLIT_FRACTION_ATOL, see dense_standard/run_wp_award_dense.sh).
Prompt/story split = the sibling's own _cw_split (datasets/va_gemma_banks/score_va_gemma_banks.py), row id = the sibling's rid
(closure/cw_community/stage0_build_population.py): f"{prompt_id}_{sha1(text)[:10]}", both read by name.

Writes (never overwrites a file whose content differs; an identical file is left as it is):
  va/wp_award_population.csv.gz      id, prompt_id, prompt, story, text, label, split, n_chars   (every population row; the judge
                                     scores the eval + test rows, which are the articulated model's frame)
  va/wp_award_population_stats.json  counts, screens, input md5s
  dense_standard/data.csv            id, text, judgement, group: all rows
  dense_standard/split/{train,eval,test}.csv

  python3 build_wp_award_inputs.py [--check]      (--check: build in memory and compare with the files on disk; writes nothing)
"""
from __future__ import annotations

import argparse, csv, gzip, hashlib, io, json, re, sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
WA = HERE.parent; CW = WA.parent; REPO = CW.parents[1]
sys.path.insert(0, str(REPO / "methods/taste_decomposition/rung2/pools_ext"))
from score_bank_ext import names_from  # noqa: E402

AWARDS = CW / "wp_removals_raw/wp_toplevel_awards.jsonl.gz"
BODIES = CW / "wp_removals_raw/wp_awarded_bodies.jsonl"
MODEL = CW / "va_bank_v2/writingprompts_modeling_clean_reconstructed.csv.gz"
SPLITTER = REPO / "datasets/va_gemma_banks/score_va_gemma_banks.py"            # _cw_split
RIDDER = REPO / "methods/taste_decomposition/closure/cw_community/stage0_build_population.py"   # rid
DENSE = WA / "dense_standard"
POP = HERE / "wp_award_population.csv.gz"
STATS = HERE / "wp_award_population_stats.json"
SPLITS = ("train", "eval", "test")
SALT = "wp_award-split-v1"
EDIT_LINE = re.compile(r"^[^A-Za-z0-9\n]*(edit|edited|edits|update|updated)\b", re.I | re.M)
THANKS = re.compile(r"\b(thanks|thank you|thx|ty)\b", re.I)
RECEPTION = re.compile(r"\b(gold|gilded|gilding|gild|silver|platinum|awards?|kind strangers?|upvotes?|upvoted|karma|front ?page|blew up|"
                       r"reddit premium|coins?|wholesome)\b", re.I)
sha1 = lambda t: hashlib.sha1(str(t).encode()).hexdigest()
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
E2_CANDS = [REPO / f"methods/taste_decomposition/rung2/rung2v2_candidates_{f}_e2.csv" for f in ("qwen14b", "phi4")]

# ------------------------------------------------------------------ non-content cues (read by name by t2_wpextra.py: CLEAN_NAMES)
ART_LINE = re.compile(r"^[ \t]*(?:(?:&amp;|&)#x200[bBcCdD];|(?:&amp;|&)#8203;|(?:&amp;|&)nbsp;|(?:&amp;|&)#160;|(?:&amp;|&)#xa0;"
                      r"|[​‌‍⁠﻿ ])+[ \t]*$", re.M)
ART_ZW = re.compile(r"(?:&amp;|&)#x200[bBcCdD];|(?:&amp;|&)#8203;|[​‌‍⁠﻿]")
ART_NB = re.compile(r"(?:&amp;|&)nbsp;|(?:&amp;|&)#160;|(?:&amp;|&)#xa0;| ")
PLATFORMS = r"(?:patreon|ko-?fi|twitter|instagram|tumblr|wattpad|royal ?road|substack|discord|youtube|tiktok|medium|amazon|kindle)"
CUE_STRONG = re.compile(                             # a link, or a request to follow / read more
    r"https?://|www\.|\]\((?:https?://|/?r/|/?u/|www\.)"
    r"|\b(?:follow|subscribe|sub)\b[^\n.!?]{0,60}\b(?:for more|stories|writing|subreddit|sub|page|profile|patreon|account|work)\b"
    r"|\b(?:check out|check it out|read|find|see|enjoy)\b[^\n.!?]{0,40}\b(?:my|more of my)\b[^\n.!?]{0,40}"
    r"\b(?:stories|story|writing|works?|stuff|style|content|tales|sub|subreddit|profile|page|books?|series|blog)\b"
    r"|\bcheck (?:out|it out)\b[^\n.!?]{0,40}\b(?:this post|my|more|other|these|link|series|here)\b"
    r"|\bmore (?:stories|writing|of my (?:stories|writing|work))\b|\bmy (?:own )?(?:sub|subreddit)\b"
    r"|\b(?:part\s*(?:\d+|two|ii|three|iii)|continued|continuation|next part|more)\b[^\n.!?]{0,40}\b(?:below|in the comments|in the replies|in a reply)\b"
    r"|\bif you (?:liked|enjoyed|like|enjoy)\b[^\n.!?]{0,30}\b(?:this|it|that|the story|my|these|stories|reading)\b"
    r"|\b(?:follow|find|support|check out|join)\b[^\n.!?]{0,40}\b" + PLATFORMS + r"\b|\bmy " + PLATFORMS + r"\b|\b(?:patreon|ko-?fi)\b", re.I)
CUE_WEAK = re.compile(r"(?<![A-Za-z0-9_])/?[ru]/[A-Za-z0-9_-]{2,}")          # a bare subreddit or user mention
MDLINK = re.compile(r"\[([^\]\n]*)\]\([^)\n]*\)")
URL = re.compile(r"\(?https?://\S+|\(?www\.\S+")
QUOTED = re.compile(r"[“”]|^[\s*_>]*\"|\"[^\"\n]*\"")
HRULE = re.compile(r"^[ \t>]*(?:\\?[-*_=~—–][ \t]*){3,}$")
SENT_END = re.compile(r"[.!?…][\"”’)\]*_]*\s+")
OPENER = re.compile(r"^[\s*_>#(\[\\-]*(?:thanks?\b|thank you|ty\b|if you|hope you|i hope|edit|update|ps\b|p\.s|note|author|a/n|suggestions|feedback|"
                    r"comments|want (?:to|more)|for more|more\b|find\b|check\b|follow|subscribe|this (?:story|is (?:part|story|chapter))|part\b|"
                    r"previous|next\b|my (?:sub|other)|written)", re.I)
WEAK_MAX, SHORT, LINE_MAX, KEEP_MIN = 100, 300, 600, 200
CLEAN_NAMES = ["ART_LINE", "ART_ZW", "ART_NB", "PLATFORMS", "CUE_STRONG", "CUE_WEAK", "MDLINK", "URL", "QUOTED", "HRULE", "SENT_END", "OPENER",
               "WEAK_MAX", "clean_story"]


def clean_story(story):
    """an r/WritingPrompts story without its non-content cues. Unchanged stories are returned as they are; idempotent.
    (a) editor artefacts, anywhere: zero-width characters and their entities are deleted, non-breaking spaces become spaces, and a
        line that holds only artefacts becomes a paragraph break.
    (b) sign-off lines, at the END only. From the last line upwards, a line with a cue (CUE_STRONG: a link or a request to follow /
        read more; CUE_WEAK: a bare r/ or u/ mention) is dropped when it is a sign-off line: <= 300 visible characters (links count
        by their text), or <= 600 with the cue in its first sentence or an author-note opening (OPENER); a weak cue alone only in a
        line of <= 100 visible characters or with an author-note opening. In a longer content line only its trailing sentences that
        carry a strong cue are dropped; a link inside a quoted dialogue line is unlinked (its words kept) and the scan stops.
        Horizontal rules and blank lines left at the end by a removal go too; nothing is removed when < 200 characters would remain."""
    s = story
    if ART_ZW.search(s) or ART_NB.search(s):
        s = ART_LINE.sub("\x00", s)
        s = re.sub(r"\n*\x00(?:[ \t]*\n*\x00)*\n*", "\n\n", s)
        s = ART_ZW.sub("", s); s = ART_NB.sub(" ", s)
        s = s.strip("\n")
    cue = lambda t: CUE_STRONG.search(t) or CUE_WEAK.search(t)
    lines = s.rstrip().split("\n"); cut = False
    while lines:
        last = lines[-1]
        if not last.strip() or (cut and HRULE.match(last)):
            lines.pop(); continue
        if not cue(last) or len("\n".join(lines[:-1]).strip()) < KEEP_MIN:
            break
        un = MDLINK.sub(r"\1", last); vis = len(URL.sub("", un))
        if not cue(un) and QUOTED.search(un):
            lines[-1] = un; cut = True; break
        if not CUE_STRONG.search(last):
            if vis <= WEAK_MAX or (vis <= LINE_MAX and OPENER.match(last)):
                lines.pop(); cut = True; continue
            break
        st = [0] + [m.end() for m in SENT_END.finditer(last) if m.end() < len(last)]
        if vis <= SHORT or (vis <= LINE_MAX and (cue(last[:st[1]] if len(st) > 1 else last) or OPENER.match(last))):
            lines.pop(); cut = True; continue
        k = len(st)
        while k > 0 and CUE_STRONG.search(last[st[k - 1]:st[k] if k < len(st) else len(last)]):
            k -= 1
        if k == len(st) or (k == 0 and vis > LINE_MAX):
            break
        if k == 0:
            lines.pop(); cut = True; continue
        lines[-1] = last[:st[k]].rstrip(); cut = True; break
    return "\n".join(lines).rstrip() if cut else s


def _artefacts_only(story):
    """step (a) of clean_story alone (for the report: which change was an artefact, which a sign-off)"""
    s = story
    if ART_ZW.search(s) or ART_NB.search(s):
        s = ART_LINE.sub("\x00", s); s = re.sub(r"\n*\x00(?:[ \t]*\n*\x00)*\n*", "\n\n", s)
        s = ART_ZW.sub("", s); s = ART_NB.sub(" ", s); s = s.strip("\n")
    return s


def clean_report(M, rng_seed=20261115, n_show=10):
    """what clean_story does: rows changed per label (artefact / sign-off), 10 random removed sign-offs, the sibling's candidates"""
    import random
    a = M.story.map(_artefacts_only)
    art, so = a != M.story, a != M.clean
    by = lambda m: {str(k): dict(rows=int(v.sum()), share=round(float(v.mean()), 4)) for k, v in m.groupby(M.label)}
    removed = [x.rstrip()[len(c):].strip() for x, c in zip(a[so], M.clean[so]) if x.rstrip().startswith(c)]
    unlinked = int(so.sum()) - len(removed)
    show = random.Random(rng_seed).sample(removed, min(n_show, len(removed)))
    cands, changed = 0, []
    for f in E2_CANDS:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                cands += 1; c = clean_story(r["story"])
                if c != r["story"]:
                    s_ = _artefacts_only(r["story"])
                    changed.append(dict(cand_id=r["cand_id"], artefacts=s_ != r["story"],
                                        removed_signoff=s_.rstrip()[len(c):].strip()[:200] if s_ != c and s_.rstrip().startswith(c) else ""))
    return dict(changed=by(art | so), artefacts=by(art), signoff=by(so), signoff_lines_unlinked_only=unlinked,
                removed_signoff_chars_median=int(pd.Series([len(x) for x in removed]).median()) if removed else 0,
                random_removed_signoffs=[x[:200] for x in show],
                sibling_e2_candidates=dict(n=cands, changed=len(changed), changed_by_artefacts=sum(c["artefacts"] for c in changed),
                                           signoff_removed=[c for c in changed if c["removed_signoff"]]))


def award_keys():
    """sha1(body) of every awarded top-level comment with a usable body -> comment id"""
    ids = {json.loads(l)["id"] for l in gzip.open(AWARDS, "rt") if l.strip()}
    keys, n_body = {}, 0
    for l in open(BODIES):
        if not l.strip():
            continue
        d = json.loads(l); b = d.get("body")
        if d["id"] in ids:
            n_body += 1
            if b and b not in ("[removed]", "[deleted]"):
                keys.setdefault(sha1(b), d["id"])
    return ids, n_body, keys


def reception(story):
    return any(THANKS.search(line) and RECEPTION.search(line) for line in story.split("\n"))


def build():
    split_ = names_from(SPLITTER, ["_cw_split"])["_cw_split"]
    rid = names_from(RIDDER, ["rid"], extra={"hashlib": hashlib})["rid"]
    ids, n_body, keys = award_keys()
    M = pd.read_csv(MODEL, dtype=str, keep_default_na=False)
    ps = [split_(t) for t in M.text]
    M["prompt"] = [p for p, _ in ps]; M["story"] = [s for _, s in ps]
    M["id"] = [rid(p, t) for p, t in zip(M.prompt_id, M.text)]
    assert M.id.is_unique, "row id collision"
    M["label"] = M.story.map(lambda s: int(sha1(s) in keys))
    M["edit"] = M.story.map(lambda s: bool(EDIT_LINE.search(s)))
    M["recep"] = M.story.map(reception)
    M["drop"] = M.edit | M.recep
    S = M[~M["drop"]]
    g = S.groupby("prompt_id").label.agg(["size", "sum"])
    keep = set(g[(g["sum"] > 0) & (g["sum"] < g["size"])].index)
    P = S[S.prompt_id.isin(keep)].copy()
    h = lambda p: int(hashlib.sha256(f"{SALT}|{p}".encode()).hexdigest(), 16) % 100
    P["split"] = P.prompt_id.map(lambda p: "train" if h(p) < 70 else ("eval" if h(p) < 85 else "test"))
    assert all(t.endswith("\n\nSTORY: " + s) for t, s in zip(P.text, P.story))
    P["clean"] = P.story.map(clean_story)
    assert all(clean_story(c) == c for c in P.clean), "clean_story is not idempotent"
    cleaning = clean_report(P)
    P["text"] = [t[:len(t) - len(s)] + c for t, s, c in zip(P.text, P.story, P.clean)]
    P["story"] = P.clean
    P["n_chars"] = P.story.str.len()
    assert all(split_(t) == (p, s) for t, p, s in zip(P.text, P.prompt, P.story))
    assert P.story.map(sha1).is_unique, "the same story body under two prompt posts"
    pop = P[["id", "prompt_id", "prompt", "story", "text", "label", "split", "n_chars"]].reset_index(drop=True)
    c = lambda d, col="label": dict(rows=int(len(d)), pos=int(d[col].sum()))
    pos_all = M[M.label == 1]
    stats = dict(
        task="wp_award", label="the story received a Reddit award (gilded > 0 or total_awards_received > 0); bestof-only picks are not positives",
        inputs={str(p.relative_to(REPO)): md5(p) for p in (AWARDS, BODIES, MODEL)},
        awards=dict(award_ids=len(ids), award_ids_with_body_record=n_body, usable_award_bodies=len(keys)),
        modelling_file=dict(rows=int(len(M)), prompts=int(M.prompt_id.nunique()), award_rows=int(M.label.sum()),
                            award_prompts=int(pos_all.prompt_id.nunique())),
        screen=dict(edit_line={str(k): int(v) for k, v in M.groupby("label").edit.sum().items()},
                    reception_line={str(k): int(v) for k, v in M.groupby("label").recep.sum().items()},
                    dropped={str(k): int(v) for k, v in M.groupby("label")["drop"].sum().items()},
                    award_rows_after_screen=int(S.label.sum())),
        award_rows_without_same_prompt_negative=int(S[(S.label == 1) & ~S.prompt_id.isin(keep)].shape[0]),
        cleaning=cleaning,
        population=dict(total=c(pop), groups=int(pop.prompt_id.nunique()), pos_rate=round(float(pop.label.mean()), 4),
                        **{s: dict(**c(pop[pop.split == s]), groups=int(pop[pop.split == s].prompt_id.nunique())) for s in SPLITS},
                        fractions={s: round(float((pop.split == s).mean()), 4) for s in SPLITS},
                        median_chars={str(k): int(v) for k, v in pop.groupby("label").n_chars.median().items()}),
        split_rule=f"sha256('{SALT}|' + prompt_id) % 100: < 70 train, < 85 eval, else test",
        judge_population="the eval + test rows (the articulated model's frame)")
    return pop, stats


def dense_frames(pop):
    f = lambda x: pd.DataFrame(dict(id=x.id, text=x.text, judgement=x.label.astype(int), group=x.prompt_id))
    return f(pop), {s: f(pop[pop.split == s]) for s in SPLITS}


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
    pop, stats = build()
    data, sp = dense_frames(pop)
    fr = stats["population"]["fractions"]
    assert all(abs(fr[s] - t) <= 0.15 for s, t in zip(SPLITS, (0.8, 0.1, 0.1))), f"split fractions {fr} outside the trainer check at atol .15"
    print(json.dumps(stats, indent=1))
    res = {POP: put(POP, csv_bytes(pop), gz=True, check=a.check),
           STATS: put(STATS, (json.dumps(stats, indent=1) + "\n").encode(), check=a.check),
           DENSE / "data.csv": put(DENSE / "data.csv", csv_bytes(data), check=a.check)}
    for s in SPLITS:
        res[DENSE / "split" / f"{s}.csv"] = put(DENSE / "split" / f"{s}.csv", csv_bytes(sp[s]), check=a.check)
    for k, v in res.items():
        print(f"  {v:16s} {k}")


if __name__ == "__main__":
    main()
