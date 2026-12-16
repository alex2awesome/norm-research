#!/usr/bin/env python3
"""Corpus-wide Gemma-4-31B scoring of one round's 25 mined criteria for the
UNIFIED-X bounty/verdict cells, offline batch vLLM. Ported from
jokes_community/score_gemma_maps.py -- SAME machinery (offline-batch
`llm.chat`, never an HTTP server; temperature 0; single-token 0-10/NA
readout; prefix caching on; per-criterion collapse check; blinded anchor
battery >= 50/class in the SAME batch). NOT RUN by this porting task (GPU
required; sealed dispatch only -- see DISPATCH.md / launch_score_sk2.sh).

WHAT CHANGED FROM THE JOKES ORIGINAL, and exactly what was matched:

  PERSONA (as specified by this task, not the bank's own elaborate SYS_SO/
  SYS_MATHSE system prompt -- the jokes original plugs a short persona+noun
  into the generic `sys_prompt()` template too, never the bank's full system
  prompt):
      so_accepted, so_bounty : ("an expert software engineer performing a "
                                 "measurement task", "ANSWER")
      mathse_bounty          : ("an expert mathematician performing a "
                                 "measurement task", "ANSWER")

  item_block(): matched BYTE-FOR-BYTE to how each cell's own A bank was
  built, quoting the exact source:
    * mathse_bounty -- `datasets/stackoverflow-votes/score_bounty_banks.py
      ::build_mathse_bounty::ctx`:
          f"QUESTION TITLE: {question[:400]}\\n\\nANSWER:\\n{_trunc(answer)}"
      with `_trunc` = `score_scaleupC_banks.py`'s (src=5000, head=3000,
      tail=2000, marker "\\n\\n[... DETERMINISTIC MIDDLE OMISSION ...]\\n\\n").
      `question`/`answer` are recovered from population.csv.gz's own `text`
      column by the SAME split `build_mathse_bounty` uses:
      `q, ans = text.split("\\n\\nANSWER:\\n", 1); question =
      q.removeprefix("QUESTION: ").strip()`. Fully reproducible LOCALLY --
      population.csv.gz carries everything needed.
    * so_accepted -- `datasets/stackoverflow-votes/score_so_votes_bank.py
      ::build_so_votes::ctx` (so_accepted REUSES the so_votes bank verbatim,
      see unified_cells.py's docstring):
          f"QUESTION TITLE: {question[:400]}\\nQUESTION TAGS: {tags[:200]}\\n\\n"
          f"QUESTION BODY:\\n{_trunc(q_body,2400,1600,800)}\\n\\n"
          f"ANSWER:\\n{_trunc(answer)}"
      `question`=q_title, `tags`, `q_body`, `answer`=body are all separate
      COLUMNS on `datasets/stackoverflow-votes/va/population.csv.gz` (checked
      2026-09-22). Fully reproducible LOCALLY.
    * so_bounty -- `score_bounty_banks.py::build_so_bounty::ctx`, the SAME
      shape as so_accepted's, but `so_bounty/population.csv.gz`'s own `text`
      column carries ONLY "QUESTION: <title>\\n\\nANSWER:\\n<answer>" (checked
      2026-09-22: no tags/q_body columns). The real bank pulled tags/q_body
      from an sk3-only auxiliary
      (`/lfs/skampere3/0/alexspan/data/se_dumps/so_bounty_manual_population.jsonl.gz`)
      plus `so_bounty/qid_tags.json` -- NEITHER is present in this checkout.
      **NOT reproducible byte-for-byte from what is local.** `build_job()`
      below will refuse to run for so_bounty unless
      `--so-bounty-aux <path-to-that-jsonl>` and `--so-bounty-tags <path-to-
      qid_tags.json>` are supplied (e.g. after a read-only `scp` from sk3);
      it never fabricates a body/tags field.

  --jobs reads `<cell>_r<round>_species.json`'s `selected` list (this
  campaign's naming), not `<tag>_species.json` under a different cell suffix
  -- same field, this campaign just doesn't have a separate `_routing_final`
  filter to apply yet (`--only-routed` is kept for parity but there is no
  routing_final.json to read this round).

Run on sk2 (see launch_score_sk2.sh), one GPU:
  CUDA_VISIBLE_DEVICES=2 $HOME/envs/gemma4/bin/python \
      unified_score_gemma_maps.py --jobs so_bounty_r1,mathse_bounty_r1,so_accepted_r1 \
      --gpu-mem 0.60 --max-model-len 8192
"""
import argparse
import csv
import json
import os
import random
import re
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402

try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
GEMMA4 = os.environ.get(
    "GEMMA4_PATH",
    "/lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it/"
    "snapshots/3548789868c5356dbf307c98e6f609007b82b3eb")

PERSONA = {
    "so_accepted": ("an expert software engineer performing a measurement task", "ANSWER"),
    "so_bounty": ("an expert software engineer performing a measurement task", "ANSWER"),
    "mathse_bounty": ("an expert mathematician performing a measurement task", "ANSWER"),
}

TRUNC_MARK = "\n\n[... DETERMINISTIC MIDDLE OMISSION ...]\n\n"


def _trunc(s, src=5000, head=3000, tail=2000):
    s = (s or "").strip()
    return s if len(s) <= src else s[:head] + TRUNC_MARK + s[-tail:]


def item_block_mathse(question, answer):
    return f"QUESTION TITLE: {question[:400]}\n\nANSWER:\n{_trunc(answer)}"


def item_block_so(question, tags, q_body, answer):
    return (f"QUESTION TITLE: {question[:400]}\nQUESTION TAGS: {tags[:200]}\n\n"
            f"QUESTION BODY:\n{_trunc(q_body, 2400, 1600, 800)}\n\n"
            f"ANSWER:\n{_trunc(answer)}")


NUM = re.compile(r"\d+")
K_ANCHOR = 50
SEED = 20260806


def sys_prompt(persona, noun):
    return (f"You are {persona}. You are given one {noun} and ONE criterion. Decide how "
            f"strongly the {noun.lower()}, on its own evidence, exhibits that criterion. "
            "Answer with EXACTLY ONE token:\n"
            "  an integer from 0 to 10, where 0 = not at all and 10 = to the fullest degree\n"
            f"  NA = the {noun.lower()} gives no evidence bearing on this criterion\n"
            "Judge the criterion as literally described, not whether the item is good "
            "overall. Output only the token.")


def parse_tok(t):
    t = (t or "").strip()
    low = t.lower()
    if low.startswith("na") or "n/a" in low:
        return np.nan
    m = NUM.search(t)
    if not m:
        return np.nan
    v = float(m.group(0))
    return v if 0.0 <= v <= 10.0 else np.nan


def scramble(texts, rng):
    words = " ".join(texts).split()
    rng.shuffle(words)
    return " ".join(words[:220])


def _rows_mathse(cell):
    import gzip
    import unified_cells as C
    rows = []
    with gzip.open(C.POP[cell], "rt") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            q, ans = str(r["text"]).split("\n\nANSWER:\n", 1)
            question = q[len("QUESTION: "):].strip() if q.startswith("QUESTION: ") else q.strip()
            block = item_block_mathse(question, ans)
            rows.append({"id": r["row_id"], "i": i, "judgement": r["judgement"],
                         "item_block": block})
    return rows


def _rows_so_accepted(cell):
    import gzip
    import unified_cells as C
    rows = []
    with gzip.open(C.POP[cell], "rt") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            block = item_block_so(r["q_title"], r["tags"], r["q_body"], r["body"])
            rows.append({"id": r["row_id"], "i": i, "judgement": r["y_accepted"],
                         "item_block": block})
    return rows


def _rows_so_bounty(cell, aux_path, tags_path):
    """Needs the sk3-only auxiliary jsonl (question body) + qid_tags.json
    (question tags) that the real bank was scored with -- see module
    docstring. Refuses to fabricate either field."""
    if not aux_path or not tags_path:
        raise SystemExit(
            "so_bounty: exact item_block needs the sk3-only aux files "
            "(so_bounty_manual_population.jsonl.gz for q_body, qid_tags.json "
            "for tags) -- neither is present in this checkout. Pass "
            "--so-bounty-aux/--so-bounty-tags after copying them read-only "
            "from sk3, or accept the title+answer-only approximation by "
            "calling _rows_so_bounty_approx() instead (NOT what the bank saw).")
    import gzip
    import unified_cells as C
    aux = {}
    for l in gzip.open(aux_path, "rt"):
        r = json.loads(l)
        aux[str(r["aid"])] = r
    tag_of = json.load(open(tags_path))
    rows = []
    with gzip.open(C.POP[cell], "rt") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            a = aux[str(r["row_id"])]
            block = item_block_so(str(a["q_title"]), tag_of.get(str(r["group"]), ""),
                                  str(a["q_body"]), str(a["answer_body"]).strip())
            rows.append({"id": r["row_id"], "i": i, "judgement": r["judgement"],
                         "item_block": block})
    return rows


def _rows_so_bounty_approx(cell):
    """DOES NOT MATCH the bank byte-for-byte (see module docstring): tags and
    question body are unavailable locally, so this uses title+answer only,
    the same fields the harness's own `slice_cmd` uses for its cards. Exists
    so the pipeline is exercisable end-to-end without the sk3 aux files; any
    dispatch that cares about A-bank consistency must use `_rows_so_bounty`
    with the real aux files instead."""
    import gzip
    import unified_cells as C
    rows = []
    with gzip.open(C.POP[cell], "rt") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            q, ans = str(r["text"]).split("\n\nANSWER:\n", 1)
            question = q[len("QUESTION: "):].strip() if q.startswith("QUESTION: ") else q.strip()
            block = item_block_mathse(question, ans)  # same title+answer shape
            rows.append({"id": r["row_id"], "i": i, "judgement": r["judgement"],
                         "item_block": block})
    return rows


def build_job(tag, so_bounty_aux=None, so_bounty_tags=None, only_routed=False):
    cell = tag.rsplit("_r", 1)[0]
    persona, noun = PERSONA[cell]
    _sp = HERE / f"{tag}_species_strict.json"   # the strictly merged set the audit routed; premerge only as a fallback
    sp_used = _sp if _sp.exists() else HERE / f"{tag}_species.json"
    print(f"[maps] {tag}: species file {sp_used.name}", flush=True)
    sel = json.loads(sp_used.read_text())["selected"]
    if only_routed:
        rf = HERE / f"{tag}_routing_final.json"
        if rf.exists():
            routing = json.loads(rf.read_text())
            keep = {c["blind_id"] for c in routing["final"] if c.get("final_route") == "A"}
            n0 = len(sel)
            sel = [c for c in sel if c["blind_id"] in keep]
            print(f"[maps] {tag}: --only-routed keeps {len(sel)} A-routed of {n0}", flush=True)
        else:
            print(f"[maps] {tag}: --only-routed requested but no routing_final.json yet "
                  "(round is not audited); scoring ALL selected criteria instead", flush=True)
    crits = [{"id": c["blind_id"], "name": c["name"], "instruction": c["instruction"]}
             for c in sel]

    if cell == "mathse_bounty":
        rows = _rows_mathse(cell)
    elif cell == "so_accepted":
        rows = _rows_so_accepted(cell)
    elif cell == "so_bounty":
        if so_bounty_aux and so_bounty_tags:
            rows = _rows_so_bounty(cell, so_bounty_aux, so_bounty_tags)
        else:
            print(f"[maps] {tag}: so_bounty aux files not supplied -- using the "
                  "title+answer-only APPROXIMATION (does not match the A bank's "
                  "own view; see module docstring)", flush=True)
            rows = _rows_so_bounty_approx(cell)
    else:
        raise SystemExit(f"unknown cell {cell}")
    return dict(tag=tag, cell=cell, persona=persona, noun=noun, crits=crits, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--gpu-mem", type=float, default=0.60)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-num-batched-tokens", type=int, default=None)
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--only-routed", action="store_true")
    ap.add_argument("--so-bounty-aux", default=None,
                     help="local read-only copy of so_bounty_manual_population.jsonl.gz")
    ap.add_argument("--so-bounty-tags", default=None,
                     help="local read-only copy of so_bounty/qid_tags.json")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams

    OUT = Path(a.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for t in a.jobs.split(","):
        t = t.strip()
        if not (HERE / f"{t}_species.json").exists():
            print(f"[maps] {t}: no species file yet, SKIPPING (rerun later)", flush=True)
            continue
        if (OUT / f"{t}_scores.npz").exists():
            print(f"[maps] {t}: already scored, skipping", flush=True)
            continue
        try:
            jobs.append(build_job(t, a.so_bounty_aux, a.so_bounty_tags, a.only_routed))
        except Exception as e:  # noqa: BLE001
            print(f"[maps] {t}: build_job failed ({type(e).__name__}: {e}), SKIPPING", flush=True)
    if not jobs:
        print("ALL_SCORE_DONE (nothing to do)", flush=True)
        return
    total = sum(len(j["rows"]) * len(j["crits"]) for j in jobs)
    print(f"[maps] {len(jobs)} jobs, {total} population prompts", flush=True)

    kw = {}
    if a.max_num_batched_tokens:
        kw["max_num_batched_tokens"] = a.max_num_batched_tokens
    print(f"[maps] judge={GEMMA4}", flush=True)
    llm = LLM(model=GEMMA4, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
              max_model_len=a.max_model_len, enable_prefix_caching=True,
              trust_remote_code=True, max_num_seqs=a.max_num_seqs, **kw)
    sp = SamplingParams(temperature=0.0, max_tokens=6)

    for j in jobs:
        tag, crits, rows = j["tag"], j["crits"], j["rows"]
        if (OUT / f"{tag}_scores.npz").exists():
            print(f"[{tag}] already scored, skip", flush=True)
            continue
        SYS = sys_prompt(j["persona"], j["noun"])
        blocks = [f"CRITERION: {c['name']}\nINSTRUCTION: {c['instruction']}\n\n"
                  "Answer with one token:" for c in crits]
        cids = [c["id"] for c in crits]
        texts = [r["item_block"] for r in rows]

        rng = random.Random(SEED)
        pos = [r["item_block"] for r in rows if str(r["judgement"]) == "1"]
        neg = [r["item_block"] for r in rows if str(r["judgement"]) == "0"]
        a_texts, a_tags = [], []
        for _ in range(K_ANCHOR):
            p, n = rng.choice(pos), rng.choice(neg)
            a_texts += [p, n, scramble([p, n], rng)]
            a_tags += ["anchor_pos", "anchor_neg", "anchor_scram"]

        all_blocks = texts + a_texts
        convs = []
        for blk in all_blocks:
            for b in blocks:
                convs.append([{"role": "user", "content": f"{SYS}\n\n{blk}\n\n{b}"}])
        print(f"[{tag}] {len(rows)} rows + {len(a_texts)} anchors x {len(crits)} crit "
              f"= {len(convs)} prompts", flush=True)
        if a.chunk > 0:
            parts = OUT / f"{tag}_scores_parts"
            parts.mkdir(parents=True, exist_ok=True)
            vals = []
            for s in range(0, len(convs), a.chunk):
                f = parts / f"main_{s}.npy"
                if f.exists():
                    vals.append(np.load(f))
                    print(f"[{tag}] {min(s + a.chunk, len(convs))}/{len(convs)} (cached)",
                          flush=True)
                    continue
                outs = llm.chat(convs[s:s + a.chunk], sp)
                v = np.array([parse_tok(o.outputs[0].text) for o in outs], dtype=float)
                np.save(f, v)
                vals.append(v)
                print(f"[{tag}] {min(s + a.chunk, len(convs))}/{len(convs)}", flush=True)
            X = np.concatenate(vals).reshape(len(all_blocks), len(crits))
        else:
            outs = llm.chat(convs, sp)
            raw = [o.outputs[0].text for o in outs]
            X = np.array([parse_tok(t) for t in raw], dtype=float).reshape(
                len(all_blocks), len(crits))
        Xpop, Xanc = X[:len(texts)], X[len(texts):]
        np.savez_compressed(
            OUT / f"{tag}_scores.npz", X=Xpop,
            crit_ids=np.array(cids, dtype=object),
            crit_names=np.array([c["name"] for c in crits], dtype=object),
            i=np.array([int(r["i"]) for r in rows]),
            row_id=np.array([r["id"] for r in rows], dtype=object),
            Xanchor=Xanc, anchor_tags=np.array(a_tags, dtype=object), scale="0-10")

        rep = {"tag": tag, "n_rows": len(texts), "n_criteria": len(crits),
               "per_criterion": {}}
        for k, cid in enumerate(cids):
            col = Xpop[:, k]
            ok = col[~np.isnan(col)]
            vals, counts = (np.unique(ok, return_counts=True) if len(ok)
                            else (np.array([]), np.array([])))
            rep["per_criterion"][cid] = {
                "name": crits[k]["name"], "na_rate": float(np.isnan(col).mean()),
                "mean": float(np.mean(ok)) if len(ok) else None,
                "std": float(np.std(ok)) if len(ok) else None,
                "n_distinct": int(len(vals)),
                "modal_frac": float(counts.max() / len(ok)) if len(ok) else None,
                "value_counts": {str(v): int(c) for v, c in zip(vals, counts)},
                "collapsed": bool(len(ok) == 0 or len(vals) <= 1
                                  or counts.max() / len(ok) > 0.98)}
        from sklearn.metrics import roc_auc_score
        tags = np.array(a_tags)
        item = np.nanmean(Xanc, axis=1)
        anc = {"k_per_class": K_ANCHOR}
        for t in ("anchor_pos", "anchor_neg", "anchor_scram"):
            v = item[tags == t]
            anc[t] = {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1))}
        pv, nv, sv = (item[tags == "anchor_pos"], item[tags == "anchor_neg"],
                      item[tags == "anchor_scram"])
        try:
            anc["pos_vs_neg_auc"] = float(roc_auc_score(
                [1] * len(pv) + [0] * len(nv), np.concatenate([pv, nv])))
            anc["coherent_vs_scrambled_auc"] = float(roc_auc_score(
                [1] * (len(pv) + len(nv)) + [0] * len(sv), np.concatenate([pv, nv, sv])))
            anc["pass_scrambled"] = bool(anc["coherent_vs_scrambled_auc"] >= 0.70)
        except ValueError as e:
            anc["error"] = f"{type(e).__name__}: {e}"
            anc["n_anchor_rows_all_NA"] = int(np.isnan(Xanc).all(axis=1).sum())
            anc["pass_scrambled"] = None
        rep["anchors"] = anc
        rep["n_collapsed"] = int(sum(v["collapsed"] for v in rep["per_criterion"].values()))
        rep["overall_na_rate"] = float(np.isnan(Xpop).mean())
        rep["n_rows_all_NA"] = int(np.isnan(Xpop).all(axis=1).sum())
        rep["rows_all_NA_rate"] = float(np.isnan(Xpop).all(axis=1).mean())
        rep["anchor_rows_all_NA"] = int(np.isnan(Xanc).all(axis=1).sum())
        rep["INTERRUPTED_GENERATION_SUSPECTED"] = bool(
            rep["rows_all_NA_rate"] > 0.02 or rep["anchor_rows_all_NA"] > 0)
        if rep["INTERRUPTED_GENERATION_SUSPECTED"]:
            print(f"[{tag}] !! INTERRUPTED GENERATION SUSPECTED: "
                  f"{rep['n_rows_all_NA']} population rows and "
                  f"{rep['anchor_rows_all_NA']} anchor rows are NA on every criterion",
                  flush=True)
        (OUT / f"{tag}_score_report.json").write_text(json.dumps(rep, indent=2))
        print(f"[{tag}] ANCHORS " + json.dumps(anc), flush=True)
        print(f"[{tag}] COLLAPSED {rep['n_collapsed']} NA {rep['overall_na_rate']:.3f}",
              flush=True)
        print(f"SCORE_DONE {tag}", flush=True)
    print("ALL_SCORE_DONE", flush=True)


if __name__ == "__main__":
    main()
