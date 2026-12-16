#!/usr/bin/env python3
"""H2 of the preregistered gap-explanation battery
(notes/2026-08-21__rung12_design_gap_consequences.md, "PREREG (2026-09-08)"):
does POST-TRAINING transmission explain articulability gaps?

Test: score each cell's Gemma-chosen top-24 articulated criteria with a BASE
model and its INSTRUCT sibling at matched scale (Llama-3.1-8B vs
Llama-3.1-8B-Instruct). If H2 holds, the instruct-minus-base validity delta
is larger in high-gap fields (peer_verdict) than in low-gap ones (nc, cw).

Item frames are the G1 scorers' frames, IMPORTED from those scripts, never
paraphrased (the item context is byte-identical to G1):
  cw   : rung2_score_bank_cw.SYS_CW + ctx(prompt, story)         [g1_score_forms_cw.py]
  peer : g1_score_forms_peer.SYS + "ABSTRACT:\\n{t}"               [g1_score_forms_peer.py]
  nc   : g1_score_forms_nc.SYS + "PUBLIC COMMENT:\\n{t[:4000]}"    [g1_score_forms_nc.py]
Scale is 0-10 integer + NA for EVERY cell. The cw SYS text natively defines a
1.0/0.5/0.0 scale; ONLY those three scale lines are swapped for the 0-10 line
the peer/nc SYS texts use (asserted single-substring replacement); everything
else in the cw frame is byte-identical to G1.
Criterion block (both models):
    "CRITERION: <name>\\n<definition>\\n\\nAnswer (0-10 or NA): "
(trailing space: Gemma tokenizes " 7" as ['▁','7'], so the '▁' has to be in
the prompt for the first generated token to be the bare digit).
BASE     = plain completion prompt (SYS + item context + block) via llm.generate
INSTRUCT = the same content as ONE user message via llm.chat (as the G1 scorers)

READOUT (identical for both models; free generation made the base legs
degenerate): first-token logprobs, SamplingParams(T=0, max_tokens=1,
logprobs=30). Candidate first tokens = the single-token forms of "0".."9" and
" 0".." 9" (variants summed per digit; "10" shares its first token with "1"
under Gemma and is covered by it — a tokenizer with its own single "10" token
gets value 10 added), plus "NA"/" NA". Score = sum_d p(d)*d / sum_d p(d);
also stored: X_argmax (modal digit), X_pna (prob mass on NA first tokens),
X_digit_mass (digit mass as a fraction of the returned top-30 mass),
X_digit_mass_abs (absolute), X_top30_mass. Score = NaN iff X_digit_mass < .05.
Item texts are token-truncated to <=2000 tokens with the model tokenizer before
the prompts are built (and further shrunk per item if the longest criterion
block would push the prompt past max_model_len).

Anchor battery per cell x model: 30 coherent items (15 pos / 15 neg) vs 30
word-scrambled texts (g1_score_forms_nc.scramble), all 24 criteria; the
coherent-vs-scrambled AUC of the item-mean score < .8 flags the model
UNRELIABLE on that cell.

Readout per cell x model (conventions of g1_surface_readout_peer.py): per-
criterion univariate |AUC-.5|+.5 vs the label (NaN -> -1), their mean, and the
24-criterion bank OOF AUC: GroupKFold-5 by the cell's group column (prompt_id
/ ntitle-group / docket), median-impute + missing indicator, HGB(max_iter=300,
lr=.06, leaves=15), seeds 0-2 averaged as probabilities.

Degeneracy gate (added after the Llama-3.1-8B run collapsed onto one value):
per cell x model the histogram of ROUNDED expected-value scores, score_std,
modal_frac and n_distinct are reported; score_std < .3 or fewer than 3
distinct rounded values flags the leg DEGENERATE, alongside the anchor gate.

Model pair is parametrised (--base-path / --instruct-path accept a snapshot
dir or a models--* cache root; --tag names the outputs):
  run 1 (default paths, no --tag)  Llama-3.1-8B vs -Instruct
      -> h2_scores_<cell>_<model>.npz, h2_report.json, h2_parts/   [DEGENERATE]
  run 2 (--tag gemma3_12b)         google/gemma-3-12b-pt vs gemma-3-12b-it
      -> h2_gemma3_12b_scores_<cell>_<model>.npz, h2_gemma3_12b_report.json
Multimodal checkpoints (config has vision_config) get the repo's Gemma flags:
trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0}.

Run on sk3, GPU 6 only (HOME pinned to /lfs), e.g. the Gemma-3 pair:
  export HOME=/lfs/skampere3/0/alexspan
  cd $HOME/norm-research/methods/taste_decomposition/rung2
  setsid nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6 \\
    $HOME/envs/gemma4/bin/python h2_base_vs_instruct.py --tag gemma3_12b \\
      --base-path /lfs/skampere3/0/shared_hf_cache/models--google--gemma-3-12b-pt \\
      --instruct-path /lfs/skampere3/0/shared_hf_cache/models--google--gemma-3-12b-it \\
      --util 0.22 --max-model-len 3072 --max-num-seqs 48 > h2_gemma3_12b.log 2>&1 < /dev/null &
Knobs: --util (env H2_GPU_UTIL, .14), --max-model-len (H2_MAX_MODEL_LEN, 3072),
--max-num-seqs (64).  --build-only : load data + tokenizers, build/fit prompts,
print samples, exit (no vLLM import, CPU only).
Chunk-checkpointed in h2[_<tag>]_parts/*.lp.npz (resume-safe; the ".lp"
schema never resumes from free-generation chunks). Outputs:
  h2[_<tag>]_scores_<cell>_<base|instruct>.npz  (X, X_argmax, X_pna,
      X_digit_mass, X_digit_mass_abs, X_top30_mass, ids, crit_names, anchor_X,
      anchor_X_digit_mass, anchor_tags, y, groups, raw = greedy first token)
  h2[_<tag>]_report.json
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

_LFS_HOME = "/lfs/skampere3/0/alexspan"
if os.path.isdir(_LFS_HOME):                      # AFS tokens expire under nohup
    os.environ["HOME"] = _LFS_HOME
    os.environ.setdefault("HF_HOME", f"{_LFS_HOME}/hf_cache")
    os.environ.setdefault("VLLM_CACHE_ROOT", f"{_LFS_HOME}/.cache/vllm")
    os.environ.setdefault("TRITON_CACHE_DIR", f"{_LFS_HOME}/.cache/triton")
    os.environ.setdefault("XDG_CACHE_HOME", f"{_LFS_HOME}/.cache")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import multiprocessing as _mp  # noqa: E402

try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

REPO = Path(os.environ.get("NR_REPO", "/lfs/skampere3/0/alexspan/norm-research"))
HERE = REPO / "methods/taste_decomposition/rung2"
CLOSURE = REPO / "methods/taste_decomposition/closure"
T0 = REPO / "methods/taste_decomposition/fusion/t0_rows"
HF_CACHE = Path(os.environ.get("H2_HF_CACHE", "/lfs/skampere3/0/shared_hf_cache"))
MODEL_DEFAULTS = {"base": HF_CACHE / "models--meta-llama--Llama-3.1-8B",
                  "instruct": HF_CACHE / "models--meta-llama--Llama-3.1-8B-Instruct"}

MAX_MODEL_LEN = int(os.environ.get("H2_MAX_MODEL_LEN", "3072"))   # overridable by CLI
GPU_UTIL = float(os.environ.get("H2_GPU_UTIL", "0.14"))
MAX_NUM_SEQS = 64
MODAL_FRAC_CEIL = 0.8        # DEGENERATE if the modal non-NA value exceeds this share
MIN_DISTINCT = 3             # ... or fewer than this many distinct non-NA values
SCORE_STD_FLOOR = 0.3        # DEGENERATE if the expected-value score std < this
                             # (MIN_DISTINCT above now counts distinct ROUNDED EV scores)
ITEM_TOK_BUDGET = 2000
GEN_TOKENS = 1               # first-token logprob readout
TOP_LOGPROBS = 30
DIGIT_MASS_FLOOR = 0.05      # score = NaN when digit mass (fraction of top-30) < this
PROMPT_SLACK = 24            # tokens kept free below max_model_len beyond GEN_TOKENS
CHUNK_PROMPTS = 8000         # <= prompts per llm call (chunked, checkpointed)
N_ANCHOR = 30                # coherent items (and as many scrambled)
ANCHOR_AUC_FLOOR = 0.8
SEED = 20260908
CELLS = ("peer", "nc", "cw")     # small cells first so partial results land early
KINDS = ("base", "instruct")     # sequential: base, then instruct


def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


# ---- G1 frames, imported (SYS texts, ctx, TRUNC, scramble, parse_tok) --------
S = _mod(HERE / "rung2_score_bank_cw.py", "h2_r2score")     # SYS_CW, ctx
P = _mod(HERE / "g1_score_forms_peer.py", "h2_g1peer")       # SYS (peer)
N = _mod(HERE / "g1_score_forms_nc.py", "h2_g1nc")           # SYS, TRUNC, scramble, parse_tok

_CW_SCALE_OLD = ("  1.0 = clearly satisfies the criterion\n  0.5 = partly, weakly, "
                 "inconsistently, or borderline\n"
                 "  0.0 = clearly fails or cuts against the criterion\n")
_CW_SCALE_NEW = ("  an integer from 0 to 10, where 0 = not at all and 10 = to the "
                 "fullest degree\n")
assert S.SYS_CW.count(_CW_SCALE_OLD) == 1, "SYS_CW scale lines drifted; refuse to guess"
SYS_CW_H2 = S.SYS_CW.replace(_CW_SCALE_OLD, _CW_SCALE_NEW)
SYS = {"cw": SYS_CW_H2, "peer": P.SYS, "nc": N.SYS}


def frame(cell, text, extra, blk):
    """SYS + item context (byte-identical to the G1 scorer of that cell) + block."""
    if cell == "cw":
        return f"{SYS_CW_H2}\n\n{S.ctx(extra, text)}\n\n{blk}"
    if cell == "peer":
        return f"{P.SYS}\n\nABSTRACT:\n{text}\n\n{blk}"
    return f"{N.SYS}\n\nPUBLIC COMMENT:\n{(text or '')[:N.TRUNC]}\n\n{blk}"


def block(name, instr):
    return f"CRITERION: {name}\n{instr}\n\nAnswer (0-10 or NA): "


def load_criteria(cell):
    top = json.load(open(HERE / f"g1_top24_{cell}.json"))
    assert len(top) == 24, (cell, len(top))
    out = []
    for t in top:
        name = t["name"]
        if cell == "cw":      # frozen_block = "CRITERION: n\nDESCRIPTION: ...[\nGUIDANCE: ...]\n\nAnswer with one token:"
            m = re.fullmatch(r"CRITERION: (.*?)\n(.*)\n\nAnswer with one token:",
                             t["frozen_block"], re.S)
            assert m and m.group(1) == name, name
            instr = m.group(2)
            if instr.startswith("DESCRIPTION: "):
                instr = instr[len("DESCRIPTION: "):]
        else:
            instr = t["definition"]
        out.append((name, instr.strip()))
    assert len({n for n, _ in out}) == 24, f"duplicate criterion names in {cell}"
    return out


# ---- first-token logprob readout -------------------------------------------
def cand_table(tok):
    """token_id -> ("digit", value) | ("na", None) for the FIRST token of every
    candidate answer string. Space-prefixed digit variants count only when they
    are a single token (BPE " 7"); under SentencePiece " 7" = ['▁','7'] and the
    '▁' is already in the prompt. "10" is its own digit only if single-token."""
    tab, notes = {}, {}

    def ids(s):
        return tok(s, add_special_tokens=False)["input_ids"]

    for d in range(10):
        for s in (str(d), f" {d}"):
            i = ids(s)
            if len(i) == 1:
                tab.setdefault(i[0], ("digit", d))
                notes[s] = int(i[0])
            else:
                notes[s] = f"multi-token {i} (not a candidate)"
    for s in ("10", " 10"):
        i = ids(s)
        if len(i) == 1 and i[0] not in tab:
            tab[i[0]] = ("digit", 10)
            notes[s] = int(i[0])
        else:
            notes[s] = f"first token {i[:1]} -> covered by the digit it starts with"
    for s in ("NA", " NA"):
        i = ids(s)
        if i and i[0] not in tab:
            tab[i[0]] = ("na", None)
            notes[s] = int(i[0]) if len(i) == 1 else f"first token {i[0]} of {i}"
    assert sum(1 for v in tab.values() if v[0] == "digit") >= 10, tab
    return tab, notes


def lp_scores(outs, tab):
    """Expected-value score over digits from the first-token top-k logprobs."""
    n = len(outs)
    ev, amax = np.full(n, np.nan), np.full(n, np.nan)
    pna, mass, massabs, top = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    raw = np.empty(n, dtype=object)
    vals = np.arange(11, dtype=float)
    for r, o in enumerate(outs):
        c = o.outputs[0]
        raw[r] = c.text
        lps = c.logprobs[0] if c.logprobs else {}
        pd, tot, na = np.zeros(11), 0.0, 0.0
        for tid, lp in lps.items():
            p = math.exp(lp.logprob)
            tot += p
            k = tab.get(int(tid))
            if k is None:
                continue
            if k[0] == "digit":
                pd[k[1]] += p
            else:
                na += p
        dm = float(pd.sum())
        top[r], massabs[r], pna[r] = tot, dm, na
        mass[r] = dm / tot if tot > 0 else 0.0
        if mass[r] >= DIGIT_MASS_FLOOR:
            ev[r] = float((pd * vals).sum() / dm)
            amax[r] = float(np.argmax(pd))
    return dict(v=ev, amax=amax, pna=pna, mass=mass, massabs=massabs, top=top, raw=raw)


# ---- data (mirrors the G1 scorers' loaders) ---------------------------------
def load_cell(cell):
    import pandas as pd
    if cell == "cw":
        pop = pd.read_csv(CLOSURE / "cw_community/cw_honest_population.csv").fillna(
            {"prompt": "", "story": ""})
        return dict(texts=[str(s) for s in pop.story], extra=[str(p) for p in pop.prompt],
                    ids=[str(i) for i in pop.id], y=pop.judgement.values.astype(int),
                    groups=[str(g) for g in pop.prompt_id], group_col="prompt_id")
    if cell == "peer":
        sys.path.insert(0, str(CLOSURE))
        L = _mod(CLOSURE / "closure_lib.py", "cl_lib_h2")
        pop = L.load_population()
        dp = pd.read_csv(CLOSURE / "peer_verdict_dense_preds.csv")
        assert (dp["judgement"].astype(int).values == pop["y"]).all()
        E = np.isin(dp["dense_split"].values, ["eval", "test"])
        texts = [str(pop["texts"][i]) for i in np.flatnonzero(E)]
        ids = [str(s) for s in np.asarray(pop["ntitle"])[E]]
        y = np.asarray(pop["y"])[E].astype(int)
        zt = np.load(T0 / "peer_verdict.npz", allow_pickle=True)
        assert [str(s) for s in zt["ids"]] == ids, "E-frame ids drifted from t0_rows"
        assert (zt["y"].astype(int) == y).all()
        groups = [str(s) for s in zt["groups"]]
        return dict(texts=texts, extra=[None] * len(texts), ids=ids, y=y, groups=groups,
                    group_col="t0_rows/peer_verdict.npz:groups (ntitle)")
    NC = CLOSURE / "nc_responded"
    sys.path.insert(0, str(NC))
    L = _mod(NC / "nc_closure_lib.py", "nc_closure_lib")
    pop = L.load_population()
    _, _, dsplit, _, _ = L.load_splits()
    E = np.isin(dsplit, ["eval", "test"])
    texts = [str(t) for t, e in zip(pop["texts"], E) if e]
    ids = [str(s) for s in pop["doc_id"][E]]
    groups = [str(s) for s in pop["docket"][E]]
    y = np.asarray(pop["y"])[E].astype(int)
    zt = np.load(T0 / "nc_responded.npz", allow_pickle=True)
    assert [str(s) for s in zt["ids"]] == ids, "E-frame ids drifted from t0_rows"
    assert (zt["y"].astype(int) == y).all()
    return dict(texts=texts, extra=[None] * len(texts), ids=ids, y=y, groups=groups,
                group_col="docket")


# ---- tokenizer-side truncation ---------------------------------------------
class Fitter:
    def __init__(self, tok, kind):
        self.tok, self.kind = tok, kind

    def n_tok(self, text, special=False):
        return len(self.tok(text, add_special_tokens=special)["input_ids"])

    def n_prompt(self, content):
        """Token count of the prompt as vLLM will see it."""
        if self.kind == "base":
            return self.n_tok(content, special=True)          # BOS + text
        ids = self.tok.apply_chat_template([{"role": "user", "content": content}],
                                           add_generation_prompt=True, tokenize=True)
        if not isinstance(ids, list):                         # BatchEncoding / dict
            ids = ids["input_ids"]
        return len(ids)

    def cut(self, text, budget):
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= budget:
            return text, False
        return self.tok.decode(ids[:budget], skip_special_tokens=True), True

    def fit(self, cell, text, extra, longest_blk):
        limit = MAX_MODEL_LEN - GEN_TOKENS - PROMPT_SLACK
        budget = ITEM_TOK_BUDGET
        t, cut = self.cut(text, budget)
        for _ in range(8):
            n = self.n_prompt(frame(cell, t, extra, longest_blk))
            if n <= limit:
                return t, cut, n
            budget -= (n - limit) + 8
            assert budget > 64, f"no room for item text in {cell} (budget={budget})"
            t, _ = self.cut(text, budget)
            cut = True
        raise RuntimeError(f"could not fit item into {MAX_MODEL_LEN} tokens ({cell})")


def build_anchors(D, fit_texts, rng):
    """30 coherent (alternating pos/neg) + 30 scrambled (nc G1 scramble of a
    pos+neg pair). cw rows keep a real writing prompt as `extra`."""
    pos = [i for i, v in enumerate(D["y"]) if v == 1]
    neg = [i for i, v in enumerate(D["y"]) if v == 0]
    rows, tags = [], []
    for k in range(N_ANCHOR):
        p, n = rng.choice(pos), rng.choice(neg)
        c = p if k % 2 == 0 else n
        rows.append((fit_texts[c], D["extra"][c]))
        tags.append("coherent_pos" if c == p else "coherent_neg")
        rows.append((N.scramble([fit_texts[p], fit_texts[n]], rng), D["extra"][c]))
        tags.append("scrambled")
    return rows, tags


# ---- scoring ---------------------------------------------------------------
PART_KEYS = ("v", "amax", "pna", "mass", "massabs", "top", "raw")


def score(llm, sp, kind, cell, tag, rows, blocks, ckdir, tab):
    """Returns dict of (n_rows x k) matrices: v (EV score), amax, pna, mass,
    massabs, top, raw. Chunks are checkpointed as *.lp.npz."""
    k = len(blocks)
    per = max(1, CHUNK_PROMPTS // k)                 # items per llm call
    parts, done, t0 = {q: [] for q in PART_KEYS}, 0, time.time()
    for s in range(0, len(rows), per):
        f = ckdir / f"{cell}_{kind}_{tag}_{s}.lp.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            for q in PART_KEYS:
                parts[q].append(z[q])
            continue
        sub = rows[s:s + per]
        contents = [frame(cell, t, e, b) for (t, e) in sub for b in blocks]
        if kind == "base":
            outs = llm.generate(contents, sp, use_tqdm=False)
        else:
            outs = llm.chat([[{"role": "user", "content": c}] for c in contents], sp,
                            use_tqdm=False)
        d = lp_scores(outs, tab)
        np.savez_compressed(f, **d)
        for q in PART_KEYS:
            parts[q].append(d[q])
        done += len(contents)
        el = max(time.time() - t0, 1e-6)
        v = d["v"]
        fin = np.isfinite(v)
        print(f"[{cell}/{kind}/{tag}] items {min(s + per, len(rows))}/{len(rows)}  "
              f"{done / el:.1f} prompts/s  chunk_na={(~fin).mean():.3f}  "
              f"score_mean={np.mean(v[fin]) if fin.any() else float('nan'):.2f}  "
              f"score_std={np.std(v[fin]) if fin.any() else float('nan'):.2f}  "
              f"n_distinct_rounded={len(set(np.round(v[fin]).astype(int))) if fin.any() else 0}  "
              f"digit_mass_mean={d['mass'].mean():.3f}  pNA_mean={d['pna'].mean():.3f}  "
              f"top30_mass_mean={d['top'].mean():.3f}", flush=True)
    return {q: np.concatenate(parts[q]).reshape(len(rows), k) for q in PART_KEYS}


# ---- readouts (g1_surface_readout_peer.py conventions) ----------------------
def oof_auc(X, y, groups):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    o = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(X, y, groups):
        imp = SimpleImputer(strategy="median", add_indicator=True)
        Xtr, Xte = imp.fit_transform(X[tr]), imp.transform(X[te])
        ps = []
        for s in (0, 1, 2):
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=.06,
                                               max_leaf_nodes=15, random_state=s)
            m.fit(Xtr, y[tr]); ps.append(m.predict_proba(Xte)[:, 1])
        o[te] = np.mean(ps, axis=0)
    return float(roc_auc_score(y, o))


def readout(X, y, groups, names, aX, atags, raw, extra=None):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    extra = extra or {}
    uni, nvalid = {}, {}
    for j, n in enumerate(names):
        col = np.nan_to_num(X[:, j], nan=-1)
        uni[n] = float(abs(roc_auc_score(y, col) - .5) + .5)
        nvalid[n] = int(np.isfinite(X[:, j]).sum())
    # anchors: coherent vs scrambled on the item-mean score
    t = np.asarray(atags)
    with np.errstate(all="ignore"):
        im = np.nanmean(aX, axis=1)
    allnan = ~np.isfinite(im)
    if allnan.any():
        im[allnan] = np.nanmedian(im) if np.isfinite(im).any() else 0.0
    coh = t != "scrambled"
    anchor = {
        "coherent_vs_scrambled_auc": float(roc_auc_score(coh.astype(int), im)),
        "pos_vs_neg_auc_coherent": float(roc_auc_score(
            (t[coh] == "coherent_pos").astype(int), im[coh])),
        "mean_score_coherent": float(np.mean(im[coh])),
        "mean_score_scrambled": float(np.mean(im[~coh])),
        "n_anchor_rows_all_nan": int(allnan.sum()),
        "anchor_na_rate": float(np.isnan(aX).mean()),
    }
    vals = X[np.isfinite(X)]
    cnt = Counter(np.round(vals).astype(int))          # histogram of ROUNDED EV scores
    hist = {str(int(v)): int(c) for v, c in sorted(cnt.items())}
    hist["NA"] = int(np.isnan(X).sum())
    modal_val, modal_n = (cnt.most_common(1)[0] if cnt else (None, 0))
    modal_frac = float(modal_n / len(vals)) if len(vals) else 1.0
    n_distinct = int(len(cnt))
    score_std = float(np.std(vals)) if len(vals) else 0.0
    return {
        "n_rows": int(X.shape[0]), "n_criteria": int(X.shape[1]),
        "na_rate": float(np.isnan(X).mean()),
        "anchor": anchor,
        "anchor_auc": anchor["coherent_vs_scrambled_auc"],
        "unreliable": bool(anchor["coherent_vs_scrambled_auc"] < ANCHOR_AUC_FLOOR),
        "score_hist_rounded": hist,
        "score_mean": float(np.mean(vals)) if len(vals) else None,
        "score_std": score_std,
        "modal_value": (int(modal_val) if modal_val is not None else None),
        "modal_frac": modal_frac,
        "n_distinct_rounded": n_distinct,
        "degenerate": bool(score_std < SCORE_STD_FLOOR or n_distinct < MIN_DISTINCT),
        "digit_mass_mean": (float(np.mean(extra["mass"])) if "mass" in extra else None),
        "digit_mass_abs_mean": (float(np.mean(extra["massabs"])) if "massabs" in extra else None),
        "p_na_mean": (float(np.mean(extra["pna"])) if "pna" in extra else None),
        "top30_mass_mean": (float(np.mean(extra["top"])) if "top" in extra else None),
        "argmax_hist": ({str(int(v)): int(c) for v, c in sorted(Counter(
            extra["amax"][np.isfinite(extra["amax"])].astype(int)).items())}
                        if "amax" in extra else None),
        "raw_top": [[s, int(c)] for s, c in Counter(map(str, raw)).most_common(15)],
        "univariate": uni, "n_valid_per_criterion": nvalid,
        "mean_univariate_validity": float(np.mean(list(uni.values()))),
        "bank_oof_auc": oof_auc(X, y, np.asarray(groups)),
    }


# ---- GPU bookkeeping --------------------------------------------------------
def gpu_used_mb():
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    try:
        out = subprocess.run(["nvidia-smi", "-i", vis, "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return float(out.strip().splitlines()[0])
    except Exception:
        return float("nan")


def free_llm(llm, used_before):
    for path in ("llm_engine.engine_core.shutdown", "llm_engine.shutdown", "shutdown"):
        try:
            obj = llm
            for a in path.split("."):
                obj = getattr(obj, a)
            obj(); print(f"[gpu] called {path}()", flush=True)
            break
        except Exception as e:
            print(f"[gpu] {path}: {type(e).__name__}: {e}", flush=True)
    del llm
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    gc.collect()
    for _ in range(24):                           # wait for the engine process to release
        u = gpu_used_mb()
        if not np.isfinite(u) or u <= used_before + 2000:
            break
        time.sleep(5)
    for p in _mp.active_children():
        print(f"[gpu] lingering child {p.pid} ({p.name}); terminating", flush=True)
        p.terminate(); p.join(10)
    print(f"[gpu] used after free: {gpu_used_mb():.0f} MiB (before load: {used_before:.0f} MiB)",
          flush=True)


def resolve_model(path):
    """Accept a snapshot dir (has config.json) or a models--* cache root."""
    p = Path(path)
    if (p / "config.json").exists():
        return p
    d = p / "snapshots"
    snaps = sorted(q for q in d.iterdir() if q.is_dir() and (q / "config.json").exists())
    assert len(snaps) == 1, f"{d}: expected one complete snapshot, found {snaps}"
    return snaps[0]


def is_multimodal(mdir):
    cfg = json.load(open(Path(mdir) / "config.json"))
    return ("vision_config" in cfg
            or any("ConditionalGeneration" in s for s in cfg.get("architectures", [])))


def main():
    global MAX_MODEL_LEN, GPU_UTIL, MAX_NUM_SEQS
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--models", default=",".join(KINDS))
    ap.add_argument("--base-path", default=str(MODEL_DEFAULTS["base"]))
    ap.add_argument("--instruct-path", default=str(MODEL_DEFAULTS["instruct"]))
    ap.add_argument("--tag", default=None,
                    help="output name infix: h2_<tag>_scores_*.npz / h2_<tag>_report.json "
                         "(omit = legacy h2_scores_*.npz / h2_report.json of the Llama run)")
    ap.add_argument("--util", type=float, default=GPU_UTIL)
    ap.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    ap.add_argument("--max-num-seqs", type=int, default=MAX_NUM_SEQS)
    a = ap.parse_args()
    MAX_MODEL_LEN, GPU_UTIL, MAX_NUM_SEQS = a.max_model_len, a.util, a.max_num_seqs
    cells = [c for c in a.cells.split(",") if c]
    kinds = [k for k in a.models.split(",") if k]
    mpaths = {"base": resolve_model(a.base_path), "instruct": resolve_model(a.instruct_path)}
    prefix = f"h2_{a.tag}_" if a.tag else "h2_"
    rep_path = HERE / f"{prefix}report.json"
    report = json.load(open(rep_path)) if rep_path.exists() else {}
    report.update({
        "design": "PREREG 2026-09-08 H2 post-training transmission: base vs instruct "
                  "judges at matched scale on the G1 top-24 articulated criteria per cell",
        "tag": a.tag,
        "config": {"max_model_len": MAX_MODEL_LEN, "gpu_memory_utilization": GPU_UTIL,
                   "max_num_seqs": MAX_NUM_SEQS, "item_token_budget": ITEM_TOK_BUDGET,
                   "gen_tokens": GEN_TOKENS, "chunk_prompts": CHUNK_PROMPTS,
                   "n_anchor_coherent": N_ANCHOR, "n_anchor_scrambled": N_ANCHOR,
                   "anchor_auc_floor": ANCHOR_AUC_FLOOR,
                   "degenerate_rule": f"score_std < {SCORE_STD_FLOOR} or "
                                      f"n_distinct_rounded < {MIN_DISTINCT}",
                   "seed": SEED,
                   "models": {k: str(mpaths[k]) for k in kinds},
                   "multimodal_flags": {k: is_multimodal(mpaths[k]) for k in kinds},
                   "scale": "integer 0-10 or NA; first-token logprob readout",
                   "readout": {"sampling": f"T=0, max_tokens=1, logprobs={TOP_LOGPROBS}",
                               "score": "sum_d p(d)*d / sum_d p(d) over digit first tokens "
                                        "(bare + single-token space-prefixed variants summed; "
                                        "'1' covers '10' under Gemma)",
                               "nan_rule": f"digit mass (fraction of top-{TOP_LOGPROBS} mass) "
                                           f"< {DIGIT_MASS_FLOOR}",
                               "block_suffix": "Answer (0-10 or NA): (trailing space)"},
                   "cw_sys_note": "SYS_CW 1.0/0.5/0.0 scale lines replaced by the 0-10 "
                                  "line (only change); item context byte-identical to G1"},
        "cells_order": cells, "models_order": kinds,
        "started": report.get("started") or time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    report.setdefault("cells", {})

    data = {c: load_cell(c) for c in cells}
    crit = {c: load_criteria(c) for c in cells}
    for c in cells:
        D = data[c]
        print(f"[data] {c}: rows={len(D['ids'])} pos={int(np.sum(D['y']))} "
              f"groups={len(set(D['groups']))} ({D['group_col']}) criteria={len(crit[c])}",
              flush=True)
    ckdir = HERE / f"{prefix}parts"
    ckdir.mkdir(exist_ok=True)

    from transformers import AutoTokenizer
    for kind in kinds:
        mdir = mpaths[kind]
        tok = AutoTokenizer.from_pretrained(str(mdir))
        F = Fitter(tok, kind)
        tab, tab_notes = cand_table(tok)
        report["config"].setdefault("candidate_tokens", {})[kind] = tab_notes
        print(f"[cands/{kind}] {json.dumps(tab_notes)}", flush=True)
        prepared = {}
        for c in cells:
            D = data[c]
            blocks = [block(n, i) for n, i in crit[c]]
            longest = max(blocks, key=F.n_tok)
            rows, ncut, maxn = [], 0, 0
            for t, e in zip(D["texts"], D["extra"]):
                tt, cut, n = F.fit(c, t, e, longest)
                rows.append((tt, e)); ncut += int(cut); maxn = max(maxn, n)
            rng = random.Random(SEED + CELLS.index(c))
            arows, atags = build_anchors(D, [r[0] for r in rows], rng)
            amax = max(F.n_prompt(frame(c, t, e, longest)) for t, e in arows)
            assert amax <= MAX_MODEL_LEN - GEN_TOKENS - PROMPT_SLACK, amax
            prepared[c] = dict(blocks=blocks, rows=rows, arows=arows, atags=atags,
                               n_truncated=ncut, max_prompt_tokens=max(maxn, amax),
                               sys_tokens=F.n_tok(SYS[c]), longest_block_tokens=F.n_tok(longest))
            print(f"[fit/{kind}] {c}: items={len(rows)} token_truncated={ncut} "
                  f"max_prompt_tokens={max(maxn, amax)} sys_tokens={F.n_tok(SYS[c])} "
                  f"longest_block_tokens={F.n_tok(longest)} prompts={len(rows) * len(blocks)}",
                  flush=True)
            if a.build_only:
                sample = frame(c, rows[0][0], rows[0][1], blocks[0])
                print(f"----- sample prompt [{c}/{kind}] ({F.n_prompt(sample)} tokens) -----\n"
                      f"{sample[:700]}\n ... \n{sample[-500:]}\n-----", flush=True)
        if a.build_only:
            continue

        used_before = gpu_used_mb()
        print(f"[gpu] used before loading {kind}: {used_before:.0f} MiB", flush=True)
        from vllm import LLM, SamplingParams
        kw = dict(model=str(mdir), tokenizer=str(mdir), dtype="bfloat16",
                  gpu_memory_utilization=GPU_UTIL, max_model_len=MAX_MODEL_LEN,
                  max_num_seqs=MAX_NUM_SEQS, enforce_eager=True,
                  enable_prefix_caching=True, tensor_parallel_size=1, seed=0,
                  disable_log_stats=True, trust_remote_code=True,
                  max_logprobs=TOP_LOGPROBS)
        if is_multimodal(mdir):        # repo's Gemma scorer flags (g2_ladder_score_cw.py)
            kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        llm = LLM(**kw)
        sp = SamplingParams(temperature=0.0, max_tokens=GEN_TOKENS, logprobs=TOP_LOGPROBS)
        print(f"[engine] {kind} loaded from {mdir} (multimodal={is_multimodal(mdir)})",
              flush=True)

        for c in cells:
            D, Pp = data[c], prepared[c]
            names = [n for n, _ in crit[c]]
            M = score(llm, sp, kind, c, "main", Pp["rows"], Pp["blocks"], ckdir, tab)
            A = score(llm, sp, kind, c, "anchors", Pp["arows"], Pp["blocks"], ckdir, tab)
            X, aX = M["v"], A["v"]
            np.savez_compressed(
                HERE / f"{prefix}scores_{c}_{kind}.npz",
                X=X, X_argmax=M["amax"], X_pna=M["pna"], X_digit_mass=M["mass"],
                X_digit_mass_abs=M["massabs"], X_top30_mass=M["top"],
                ids=np.array(D["ids"], dtype=object),
                crit_names=np.array(names, dtype=object),
                anchor_X=aX, anchor_X_digit_mass=A["mass"], anchor_X_pna=A["pna"],
                anchor_tags=np.array(Pp["atags"], dtype=object),
                y=np.asarray(D["y"]).astype(int),
                groups=np.array(D["groups"], dtype=object),
                raw=M["raw"], anchor_raw=A["raw"])
            r = readout(X, D["y"], D["groups"], names, aX, Pp["atags"], M["raw"].ravel(),
                        extra={q: M[q] for q in ("amax", "pna", "mass", "massabs", "top")})
            r.update({"model_dir": str(mdir), "group_col": D["group_col"],
                      "n_items_token_truncated": Pp["n_truncated"],
                      "max_prompt_tokens": Pp["max_prompt_tokens"],
                      "sys_tokens": Pp["sys_tokens"],
                      "longest_block_tokens": Pp["longest_block_tokens"],
                      "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
            report["cells"].setdefault(c, {})[kind] = r
            rep_path.write_text(json.dumps(report, indent=1))
            print(f"H2_CELL {c}/{kind} n={r['n_rows']} na={r['na_rate']:.3f} "
                  f"anchor_auc={r['anchor_auc']:.3f} unreliable={r['unreliable']} "
                  f"score_std={r['score_std']:.3f} modal={r['modal_value']} "
                  f"modal_frac={r['modal_frac']:.3f} n_distinct={r['n_distinct_rounded']} "
                  f"degenerate={r['degenerate']} digit_mass={r['digit_mass_mean']:.3f} "
                  f"pNA={r['p_na_mean']:.3f} "
                  f"mean_univariate={r['mean_univariate_validity']:.4f} "
                  f"bank_oof_auc={r['bank_oof_auc']:.4f}", flush=True)
        free_llm(llm, used_before)
        llm = None

    if a.build_only:
        print("H2_BUILD_ONLY_DONE", flush=True)
        return

    # ---- deltas ------------------------------------------------------------
    summary = {}
    for c in cells:
        rc = report["cells"].get(c, {})
        if "base" in rc and "instruct" in rc:
            b, i = rc["base"], rc["instruct"]
            rc["delta_instruct_minus_base"] = {
                "mean_univariate_validity": i["mean_univariate_validity"] - b["mean_univariate_validity"],
                "bank_oof_auc": i["bank_oof_auc"] - b["bank_oof_auc"],
                "per_criterion_univariate": {n: i["univariate"][n] - b["univariate"][n]
                                             for n in b["univariate"]},
                "na_rate": i["na_rate"] - b["na_rate"],
                "anchor_auc": i["anchor_auc"] - b["anchor_auc"],
                "either_unreliable": bool(b["unreliable"] or i["unreliable"]),
                "either_degenerate": bool(b["degenerate"] or i["degenerate"]),
            }
            summary[c] = {k: rc["delta_instruct_minus_base"][k]
                          for k in ("mean_univariate_validity", "bank_oof_auc",
                                    "na_rate", "anchor_auc", "either_unreliable",
                                    "either_degenerate")}
            summary[c].update({"base_oof": b["bank_oof_auc"], "instruct_oof": i["bank_oof_auc"],
                               "base_uni": b["mean_univariate_validity"],
                               "instruct_uni": i["mean_univariate_validity"],
                               "base_anchor": b["anchor_auc"], "instruct_anchor": i["anchor_auc"],
                               "base_modal_frac": b["modal_frac"],
                               "instruct_modal_frac": i["modal_frac"],
                               "base_score_std": b["score_std"],
                               "instruct_score_std": i["score_std"],
                               "base_digit_mass": b["digit_mass_mean"],
                               "instruct_digit_mass": i["digit_mass_mean"]})
    report["summary_delta_instruct_minus_base"] = summary
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rep_path.write_text(json.dumps(report, indent=1))
    print("H2_SUMMARY " + json.dumps(summary), flush=True)
    print("H2_DONE", flush=True)


if __name__ == "__main__":
    main()
