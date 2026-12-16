#!/usr/bin/env python3
"""Document-style prompts for generators that have no chat template (pretrained-only models), 2026-11-18.

A pretrained model continues a document; it does not follow an instruction. So each pool set gets a plain-text "archive"
whose records pair the prompt side of an item (brief, question, title and abstract, contest prompt) with the human text
that answered it, and whose last record is left open where the candidate text belongs. The same prompt is given, with
no chat template, to the post-trained partners of a pretrained model, so that the two differ in weights only.

  variants   A  zero-shot: header + the open record
             B  few-shot:  header + K human records + the open record            (K per pool set, below)
             C  few-shot:  as B with 2K records
             D  the variant used for the runs: B for the short texts, C for the long ones (so, mathse_bounty, reedsy)
  pilot      (2026-11-18, four pretrained models + one post-trained, 2,560 generations, temperature 1.0 unless noted) usable text:
             A 71%, B 93%, C 95%, B at temperature 0.7 85% (stories loop at the lower temperature: 34% usable). C helped the
             long texts (so .90 against .82, reedsy .93 against .88). Chosen on usability only, before any model scored the text.
  exemplars  human items of the SAME task that were held out from the dense model: for bbc / homepage / peer_curation the
             pools after the first 50 (brief + the human text it was written from); for the others the task's reference rows
             with a positive label (accepted, bounty awarded, granted, shortlisted). Never an item of the prompt being
             generated. Drawn by a hash of (pool set, pool, sample), so every model sees the same records and the six samples
             of one prompt see different ones.
  stop       every record ends with a line "=====", which is the main stop string; one-line targets also stop at a newline.

build(ps, pool, sample, variant) -> (prompt, stops, max_tokens);  clean(ps, raw) -> candidate text in the layout the chat
generators produce;  check(ps, pool, raw, finish) -> validity flags for the pilot.
"""
import hashlib, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion"))
import gen_spec as G, tasks2 as T2  # noqa: E402

SEP = "====="
POOLSETS = ["hashtagwars_verdict", "bbc", "homepage", "patent_outcome", "peer_curation", "so", "mathse_bounty", "reedsy"]
K = {"hashtagwars_verdict": 6, "bbc": 6, "homepage": 6, "patent_outcome": 3, "peer_curation": 2, "so": 2, "mathse_bounty": 2, "reedsy": 1}
N_TEST = 50
LONG = {"so", "mathse_bounty", "reedsy"}
HEAD = {
    "hashtagwars_verdict": "@midnight #HashtagWars. Entries to the nightly hashtag game: each tweet contains @midnight and the hashtag.",
    "bbc": "BBC News website. Each record gives a brief of a news story and the headline that ran on the site.",
    "homepage": "Home-page headlines of news outlets. Each record gives the outlet, a brief of the story and the headline as it ran on the outlet's home page (with its summary line where the slot has one).",
    "patent_outcome": "United States patent applications. Each record gives the title and abstract of an application and its claim 1 as filed.",
    "peer_curation": "Machine-learning conference papers. Each record gives an author's notes on a paper, followed by the paper's title and abstract as submitted.",
    "so": "Stack Overflow. Each record is a question and its accepted answer (Markdown, code in fenced blocks).",
    "mathse_bounty": "Mathematics Stack Exchange. Each record is a question and the answer that was awarded the bounty (Markdown, MathJax with $...$).",
    "reedsy": "Reedsy Prompts weekly short-story contest. Each record is a contest prompt and a shortlisted story written for it.",
}
STOP = {"hashtagwars_verdict": ["\n"], "bbc": ["\n"], "homepage": [f"\n{SEP}", "\n\n", "\nOUTLET:"], "patent_outcome": [f"\n{SEP}", "\nTITLE:", "\nCLAIM 2", "\n2. "],
        "peer_curation": [f"\n{SEP}", "\nNOTES:"], "so": [f"\n{SEP}", "\nQUESTION TITLE:"], "mathse_bounty": [f"\n{SEP}", "\nQUESTION TITLE:"], "reedsy": [f"\n{SEP}", "\nPROMPT:"]}
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)
cut = lambda t, n: t if len(t) <= n else t[:n].rstrip() + " [...]"
words50 = lambda t: max(50, int(round(len(t.split()) / 50.0)) * 50)
_C = {}


def pools(ps):
    if ("p", ps) not in _C: _C[("p", ps)] = G.load_pools(ps)
    return _C[("p", ps)]


def _real(p):
    r = p["real"]; r = json.loads(r) if isinstance(r, str) else r
    return [x["text"].split('TWEET: "', 1)[1][:-1].strip() for x in r if 'TWEET: "' in x["text"]]


def exemplars(ps):
    """-> list of dict(key=<what identifies the prompt>, **fields of one finished record)"""
    if ("e", ps) in _C: return _C[("e", ps)]
    P = pools(ps)
    if ps in ("bbc", "homepage", "peer_curation"):
        E = [dict(key=p["pool_id"], p=p, text=p["source"].strip()) for p in P[N_TEST:] if p.get("source", "").strip() and p.get("brief")]
    elif ps == "hashtagwars_verdict":
        seen, E = set(), []
        for p in P:
            if p["contest"] in seen: continue
            seen.add(p["contest"]); E += [dict(key=p["contest"], p=p, text=t) for t in _real(p) if 20 <= len(t) <= 200]
    else:
        task = {"so": "so_accepted", "mathse_bounty": "mathse_bounty", "patent_outcome": "patent_outcome", "reedsy": "reedsy_contest"}[ps]
        R = [r for r in T2.get(task)["refs"]() if int(r["y"]) == 1]
        if ps == "so": E = [dict(key=r["question"], p=dict(title=r["question"], tags=r["tags"], q_body=r["q_body"]), text=r["answer"].strip()) for r in R if 150 <= len(r["answer"]) <= 3500]
        elif ps == "mathse_bounty":
            B = {v["title"]: v["body"] for v in json.load(open(HERE / "aux/mathse_bounty_qbodies.json")).values()}
            E = [dict(key=r["question"], p=dict(title=r["question"], body=B[r["question"]]), text=r["answer"].strip()) for r in R if r["question"] in B and 150 <= len(r["answer"]) <= 3500]
        elif ps == "patent_outcome": E = [dict(key=r["id"], p=dict(title=r["title"], abstract=r["abstract"]), text=r["claim"].strip()) for r in R if 100 <= len(r["claim"]) <= 2500]
        else: E = [dict(key=r["prompt"], p=dict(prompt=r["prompt"], n_words=words50(r["story"])), text=r["story"].strip()) for r in R if 3000 <= len(r["story"]) <= 14000]
    _C[("e", ps)] = sorted(E, key=lambda e: h(f"docspec|{ps}|{e['key']}|{e['text'][:40]}"))
    return _C[("e", ps)]


def record(ps, p, text=None):
    """one record; with text=None the record is left open where the candidate belongs"""
    t = "" if text is None else " " + text
    if ps == "hashtagwars_verdict": return f"HASHTAG: {G.hashtag_of(p['prompt'])}\nTWEET:{t}"
    if ps == "bbc": return f"BRIEF:\n{p['brief'].strip()}\nHEADLINE:{t}"
    if ps == "homepage": return f"OUTLET: {p['outlet_name']}\nBRIEF:\n{p['brief'].strip()}\nHEADLINE:{t}"
    if ps == "patent_outcome": return f"TITLE: {p['title'].strip()}\nABSTRACT: {' '.join(p['abstract'].split())}\nCLAIM 1:{t}"
    if ps == "peer_curation":
        body = "" if text is None else " " + re.sub(r"^\s*TITLE:\s*", "", text)
        return f"NOTES:\n{p['brief'].strip()}\n\nTITLE:{body}"
    nl = "" if text is None else text
    if ps == "so": return f"QUESTION TITLE: {p['title'].strip()}\nQUESTION TAGS: {p['tags'].replace('|', ', ')}\n\nQUESTION:\n{cut(p['q_body'].strip(), 3000)}\n\nACCEPTED ANSWER:\n{nl}"
    if ps == "mathse_bounty": return f"QUESTION TITLE: {p['title'].strip()}\n\nQUESTION:\n{cut(p['body'].strip(), 3000)}\n\nANSWER (awarded the bounty):\n{nl}"
    if ps == "reedsy": return f"PROMPT: {p['prompt'].strip()}\nLENGTH: about {int(p['n_words']):,} words\n\nSTORY:\n{nl}"
    raise KeyError(ps)


def pkey(ps, p):
    return {"hashtagwars_verdict": p.get("contest"), "so": p.get("title"), "mathse_bounty": p.get("title"), "patent_outcome": p.get("pool_id"), "reedsy": p.get("prompt")}.get(ps, p.get("pool_id"))


def build(ps, p, sample, variant="B"):
    k = {"A": 0, "B": K[ps], "C": 2 * K[ps], "D": (2 if ps in LONG else 1) * K[ps]}[variant]; E = [e for e in exemplars(ps) if e["key"] != pkey(ps, p)]
    if ps == "hashtagwars_verdict":                         # one tweet per other contest first, so the records span hashtags
        by = {}; [by.setdefault(e["key"], []).append(e) for e in E]; order = sorted(by, key=lambda c: h(f"{p['pool_id']}|{sample}|{c}"))
        pick = [by[c][h(f"{p['pool_id']}|{sample}|{c}|{j}") % len(by[c])] for j in range((k + len(order) - 1) // max(len(order), 1)) for c in order][:k]
    else:
        pick = sorted(E, key=lambda e: h(f"docspec|{ps}|{p['pool_id']}|{sample}|{e['key']}"))[:k]
    recs = [record(ps, e["p"], e["text"]) for e in pick] + [record(ps, p)]
    return HEAD[ps] + "\n\n" + f"\n{SEP}\n".join(recs), STOP[ps], G.maxtok(ps)


def clean(ps, raw):
    t = raw or ""
    for s in [SEP] + [x.strip("\n") for x in STOP[ps] if x.strip("\n") and x.strip("\n") != SEP and len(x.strip()) > 3]:
        i = t.find("\n" + s)
        if i >= 0: t = t[:i]
    t = t.strip()
    if ps in ("hashtagwars_verdict", "bbc"): t = t.split("\n")[0].strip()
    if ps == "peer_curation" and t: t = "TITLE: " + t
    return t


def check(ps, p, raw, finish):
    """validity flags of one raw generation (pilot): what a usable candidate needs before any model scores it"""
    t = clean(ps, raw); w = t.split(); n = len(w)
    tgt = {"reedsy": lambda: int(p["n_words"]), "bbc": lambda: int(p["n_words"]), "homepage": lambda: int(p["n_words"]), "peer_curation": lambda: int(p["n_words"])}.get(ps)
    tgt = tgt() if tgt else {"hashtagwars_verdict": 12, "patent_outcome": 110, "so": 120, "mathse_bounty": 280}[ps]
    four = [" ".join(w[i:i + 4]) for i in range(max(0, n - 3))]; rep = 1 - len(set(four)) / len(four) if four else 0.0
    ok_len = (0.25 * tgt <= n <= 4 * tgt) if ps not in ("bbc", "homepage", "hashtagwars_verdict") else (2 <= n <= 60)
    shape = True
    if ps == "hashtagwars_verdict": shape = "#" in t
    if ps == "peer_curation": shape = "ABSTRACT:" in t
    leak = any(m in t for m in ("QUESTION TITLE:", "BRIEF:", "NOTES:", "HASHTAG:", "CLAIM 1:", "PROMPT:", SEP))
    return dict(n_words=n, target=tgt, empty=n == 0, stopped=finish == "stop", ok_len=bool(ok_len), loop=rep > 0.25, shape=bool(shape), leak=bool(leak),
                valid=bool(n > 0 and ok_len and rep <= 0.25 and shape and not leak and (finish == "stop" or ps in ("so", "mathse_bounty", "reedsy", "patent_outcome", "peer_curation"))))


# ---- 2026-11-18, "chat prompt plus the same examples" (source names <model>__fs): the SAME document as build(), handed to a chat model inside one
# user message. For post-trained open models (through their chat template) and closed-weight models (through their clients), so that
# RL-tuned models are compared with pretrained ones on prompts that carry the same human examples.
# (a first wording, without WHAT, was tried for a few minutes on 2026-11-18: a 3B model then wrote only the title of a paper and stopped. Its outputs are
# in fs_first_instruction_20261118/ and are not used.)
WHAT = {"hashtagwars_verdict": "the tweet", "bbc": "the headline", "homepage": "the headline (followed by its summary line where the finished records have one)",
        "patent_outcome": "the text of claim 1", "peer_curation": 'the paper\'s title, then a blank line, then "ABSTRACT:" and the full abstract',
        "so": "the accepted answer", "mathse_bounty": "the answer", "reedsy": "the whole story"}
LAST_LABEL = {"hashtagwars_verdict": "TWEET:", "bbc": "HEADLINE:", "homepage": "HEADLINE:", "patent_outcome": "CLAIM 1:", "peer_curation": "TITLE:",
              "so": "ACCEPTED ANSWER:", "mathse_bounty": "ANSWER (awarded the bounty):", "reedsy": "STORY:"}


def fs_instr(ps):
    return ('INSTRUCTION: The text below is the beginning of a plain-text archive. Its records are separated by a line of "=====". '
            f'The last record is unfinished: it stops right after the label "{LAST_LABEL[ps]}". Write the rest of that last record, that is, {WHAT[ps]}, '
            'as it would appear in the archive, in the manner of the finished records above. '
            f'Output only that text: do not repeat the label "{LAST_LABEL[ps]}", and add no separator line and no commentary.')


def fs_message(ps, p, sample, variant="D"):
    return fs_instr(ps) + "\n\n" + build(ps, p, sample, variant)[0]


def fs_raw(ps, reply):
    """a chat reply -> the text a continuation of the document would have been (a repeated final label is dropped); then clean() / check() apply as usual"""
    t = (reply or "").strip()
    if t.upper().startswith(LAST_LABEL[ps].upper()): t = t[len(LAST_LABEL[ps]):]
    return t.strip()


if __name__ == "__main__":
    for ps in POOLSETS:
        p = pools(ps)[0]; E = exemplars(ps)
        for v in "ABC":
            pr, st, mt = build(ps, p, 0, v)
            if v == "B": print(f"\n########## {ps}: {len(E)} exemplars, K={K[ps]}; prompt chars A/B/C = {len(build(ps, p, 0, 'A')[0])}/{len(pr)}/{len(build(ps, p, 0, 'C')[0])}; stops {st}; max_tokens {mt}")
        pr = build(ps, p, 0, "B")[0]; print(pr[:420].replace("\n", "\n   | ")); print("   | [...]"); print("   | " + pr[-330:].replace("\n", "\n   | ") + "<<")
