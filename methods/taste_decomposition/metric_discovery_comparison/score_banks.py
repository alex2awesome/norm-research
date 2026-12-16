"""Shared scoring pass for the metric-discovery head-to-head (plan §5.7).

Every bank -- whatever system proposed it -- is scored by OUR judge of record with OUR
prompt and OUR parser, so the comparison measures what each system DISCOVERED and not how
well its own scoring harness happens to work.

The protocol is copied from the paper's own scorer, `datasets/peer-review/vat_3y/
score_va_gemma_3y.py`, and must not drift from it:
  * judge      Gemma-4-31B-it from the shared cache, bfloat16, offline batch (never HTTP),
               temperature 0, max_tokens 6, prefix caching on;
  * prompt     one criterion at a time; system preamble then the item then
               "CRITERION: <name>\\nDESCRIPTION: <description>\\n\\nAnswer with one token:";
  * answers    1.0 clearly satisfies / 0.5 partial / 0.0 fails / NA no evidence;
  * parser     `parse_tok`, verbatim.
The only thing that varies by task is the noun for the item and the reader's role, which are
listed in ITEM below and recorded in every output file.

Scores E rows only -- the held-out evaluation rows the readout is computed on, which are the
rows no discovery system was allowed to see.

  python score_banks.py --tasks peer_revealed --systems hypothesaes hypogenic
  python score_banks.py --all                      # every ready task-system pair

Output: out/scores/<system>/<task>.npz with X (n_items x n_criteria), ids, criterion names,
the NA rate, the exact prompt, and the wall clock.  Resumable: an existing npz is skipped.
"""
from __future__ import annotations
import argparse, gzip, json, os, re, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
TD = HERE.parent
OUT = HERE / "out"
FRAME = Path(os.environ.get("MD_FRAME_DIR", str(TD / "fusion" / "t0_rows")))
# The judge of record. Same snapshot on both boxes; override the box with MD_JUDGE_PATH.
GEMMA4 = os.environ.get(
    "MD_JUDGE_PATH",
    "/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it/snapshots/3548789868c5356dbf307c98e6f609007b82b3eb")

SYS = ("You are an expert {role}. You are given {article} {item} and ONE "
       "quality criterion. Decide how strongly the {item}, on its own evidence, satisfies "
       "that criterion. Answer with EXACTLY ONE token:\n"
       "  1.0 = clearly satisfies the criterion\n  0.5 = partially / weakly / borderline\n"
       "  0.0 = fails / cuts against the criterion\n"
       "  NA = the {item} gives no evidence bearing on this criterion\n"
       "Judge the {item}'s quality, not whether it will be rewarded. Output only the token.")

# task -> (role, item noun, article).  The E frames we hold locally.
ITEM = {
    "jokes_community":         ("reader of online humour", "joke", "a"),
    "peer_verdict":            ("academic peer reviewer", "abstract", "an"),
    "peer_curation":           ("academic peer reviewer", "abstract", "an"),
    "peer_revealed":           ("academic peer reviewer", "abstract", "an"),
    "mathse_accepted_verdict": ("mathematician answering questions online", "answer", "an"),
    "mathse_vote_score":       ("mathematician answering questions online", "answer", "an"),
    "nc_responded":            ("regulatory analyst", "public comment on a proposed rule", "a"),
    "nc_outcome":              ("regulatory analyst", "public comment on a proposed rule", "a"),
    "nc_agree":                ("regulatory analyst", "public comment on a proposed rule", "a"),
    # 2026-09-22: the five late-exported tasks. Roles copied from each dataset's own judge
    # scripts (datasets/math/aops: "expert competition-mathematics editor"; bbc-mostread and
    # press-releases: "experienced news editor"; creative-writing build_cw_expert_va.py:
    # "expert fiction editor"); item nouns from the campaign adapters' `item=` fields.
    # hashtagwars' own A scoring used a deterministic codebook, not a judge role, so it takes
    # the humour family's role (same as jokes_community) with the adapter's noun "tweet".
    "aops_curation":           ("expert competition-mathematics editor", "forum solution", "a"),
    "bbc_mostread":            ("experienced news editor", "news headline", "a"),
    "cw_community":            ("expert fiction editor", "story", "a"),
    "hashtagwars_verdict":     ("reader of online humour", "tweet", "a"),
    "press_verdict":           ("experienced news editor", "press release", "a"),
    # 2026-09-25: the two ledger-only tasks added for the item-gap feature test. Roles follow the
    # same families (code review; news editing); nouns name what the item text holds.
    "code_v3":                 ("experienced open-source maintainer", "pull request", "a"),
    "homepage_curation_storygrouped": ("experienced news editor", "news headline", "a"),
}
# discovery ran on these too, but their E rows are not in fusion/t0_rows locally; they need
# their frozen eval/test rows located on sk3 before they can be scored.
NO_LOCAL_FRAME = ["si_v2", "rr_community", "so_accepted", "so_votes", "so_bounty", "mathse_bounty"]


def parse_tok(t):
    t = (t or "").strip().lower()
    if t.startswith("na") or "n/a" in t or t == "na":
        return np.nan
    if "0.5" in t or t.startswith("0.5"):
        return 0.5
    if re.search(r"\b1(\.0)?\b", t) or t.startswith("1"):
        return 1.0
    if re.search(r"\b0(\.0)?\b", t) or t.startswith("0"):
        return 0.0
    return np.nan


def metric_block(m):
    return f"CRITERION: {m['name']}\nDESCRIPTION: {m.get('description','')}\n\nAnswer with one token:"


def load_E(task):
    """E frame rows in npz order. Texts are keyed by `id` in the original frames; the
    late sk3 exports (bbc_mostread) key them by `uid` only, so fall back to the npz `uids`."""
    z = np.load(FRAME / f"{task}.npz", allow_pickle=True)
    ids = [str(i) for i in z["ids"]]
    uids = [str(u) for u in z["uids"]] if "uids" in z.files else ids
    by_id, by_uid = {}, {}
    with gzip.open(FRAME / f"{task}.texts.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if "id" in r:
                by_id[str(r["id"])] = r["text"]
            if "uid" in r:
                by_uid[str(r["uid"])] = r["text"]
    texts = []
    for i, u in zip(ids, uids):
        t = by_id.get(i)
        if t is None:
            t = by_uid.get(u)
        if t is None:
            raise KeyError(f"{task}: no text for id={i} uid={u}")
        texts.append(t)
    return ids, texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--systems", nargs="*", default=["hypothesaes", "hypogenic"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--normalized", action="store_true", default=True,
                    help="score the normalised banks (the default; the raw banks are not comparable)")
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-chars", type=int, default=5000)
    ap.add_argument("--plan-only", action="store_true", help="print the prompt count and exit")
    a = ap.parse_args()

    root = OUT / ("normalized" if a.normalized else "")
    tasks = a.tasks or [t for t in ITEM if any((root / s / t / "criteria.jsonl").exists() for s in a.systems)]
    jobs = []
    for task in tasks:
        if task not in ITEM:
            print(f"{task}: no local E frame ({'needs its eval/test rows from sk3' if task in NO_LOCAL_FRAME else 'unknown task'}), skipping")
            continue
        for s in a.systems:
            f = root / s / task / "criteria.jsonl"
            dst = OUT / "scores" / s / f"{task}.npz"
            if not f.exists() or not f.stat().st_size:
                continue
            if dst.exists():
                print(f"{s}/{task}: already scored, skipping")
                continue
            crit = [json.loads(l) for l in open(f, encoding="utf-8")]
            ids, texts = load_E(task)
            jobs.append((s, task, crit, ids, texts))

    total = sum(len(ids) * len(crit) for _, _, crit, ids, _ in jobs)
    print(f"{len(jobs)} bank(s) to score, {total:,} prompts total")
    for s, task, crit, ids, _ in jobs:
        print(f"   {s:12s} {task:26s} {len(ids):6,} items x {len(crit):3d} criteria = {len(ids)*len(crit):9,}")
    if a.plan_only or not jobs:
        return

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEMMA4)
    llm = LLM(model=GEMMA4, dtype="bfloat16", gpu_memory_utilization=a.util,
              max_model_len=a.max_model_len, enable_prefix_caching=True, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=6)

    for s, task, crit, ids, texts in jobs:
        role, item, article = ITEM[task]
        sys_prompt = SYS.format(role=role, item=item, article=article)
        blocks = [metric_block(m) for m in crit]
        t0 = time.time()
        # Truncate the item by TOKENS, not characters. The paper's scorer cut at 5,000
        # characters, which is safe for abstracts but not for Math.SE LaTeX or long public
        # comments: a 5,000-character answer can exceed 4,096 tokens and the whole run dies
        # on one item. We keep the character cut as the first pass, then trim to a token
        # budget that leaves room for the system preamble and the longest criterion block.
        overhead = max(len(tok(f"{sys_prompt}\n\n{item.upper()}:\n\n\n" + b).input_ids) for b in blocks)
        budget = a.max_model_len - overhead - 32
        convs, n_trimmed = [], 0
        for tx in texts:  # item-major so the shared prefix (system + item) caches across criteria
            body = tx[:a.max_chars]
            tids = tok(body, add_special_tokens=False).input_ids   # NOT `ids`: that is the item id list
            if len(tids) > budget:
                body = tok.decode(tids[:budget], skip_special_tokens=True)
                n_trimmed += 1
            head = f"{sys_prompt}\n\n{item.upper()}:\n{body}\n\n"
            convs += [[{"role": "user", "content": head + b}] for b in blocks]
        if n_trimmed:
            print(f"[{s}/{task}] {n_trimmed}/{len(texts)} items trimmed to the {budget}-token budget", flush=True)
        print(f"[{s}/{task}] scoring {len(convs):,} prompts ...", flush=True)
        outs = llm.chat(convs, sp)
        assert len(outs) == len(ids) * len(crit), f"{len(outs)} outputs != {len(ids)} items x {len(crit)} criteria"
        X = np.array([parse_tok(o.outputs[0].text) for o in outs], dtype=float).reshape(len(ids), len(crit))
        na = float(np.isnan(X).mean())
        dst = OUT / "scores" / s
        dst.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst / f"{task}.npz", X=X, ids=np.array(ids, dtype=object),
                            names=np.array([m["name"] for m in crit], dtype=object),
                            descriptions=np.array([m["description"] for m in crit], dtype=object),
                            na_rate=na, system=s, task=task, judge="gemma-4-31b-it",
                            n_items_trimmed=n_trimmed, token_budget=budget, max_model_len=a.max_model_len,
                            sys_prompt=sys_prompt, seconds=time.time() - t0)
        print(f"[{s}/{task}] NA {na:.3f}, {time.time()-t0:.0f}s -> {dst / (task + '.npz')}", flush=True)
    print("SCORE_DONE")


if __name__ == "__main__":
    main()
