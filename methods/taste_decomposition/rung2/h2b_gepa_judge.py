#!/usr/bin/env python3
"""H2b — judge-specific prompt optimization (GEPA-style) for the top-24 articulated
criteria of three tasks (peer-review verdict, N&C responded, story upvotes).

Design (2026-09-11): instead of the coherent-vs-scrambled anchor gate, compare
  (1) prompts optimized FOR a base model vs prompts optimized FOR its post-trained sibling;
  (2) prompts optimized for DIFFERENT post-trained judges.
Both use the same loop; the judge is the only thing that changes. Proposer and decoder =
Codex CLI on a ChatGPT subscription (`codex exec`, gpt-5.6-sol), batched 6
criteria per call, <= 2 concurrent calls.

Loop (per criterion, label-free; labels are never read by the optimizer):
  round 0   the record instruction (g1_top24_<cell>.json, as in h2_base_vs_instruct.py)
  each round
    1. execute: judge J scores N_DEV fixed dev items with block(name, instr) -> m
    2. reconstruct: the decoder sees the 12 highest- and 12 lowest-scored dev items
       (text + score, NO instruction) and writes its own (name', definition')
    3. re-execute: J scores the dev items with block(name, definition') -> m'
    4. objective = Spearman(m, m') on the 56 dev items the decoder did NOT see
       (0 if J's scores are degenerate: std < .3, < 3 distinct rounded values, or NA > 50%)
    5. propose: the proposer rewrites the instruction from textual feedback only (the
       decoder's reading, the worst rank disagreements, degeneracy stats, history);
       the candidate is scored 1-4 and kept iff it beats the incumbent by > MIN_GAIN
  final     score the FULL E-frame with the best instruction per criterion and with the
            record instruction (same judge); readout = h2_base_vs_instruct.readout
            (grouped OOF 24-criterion bank AUC, univariate, degeneracy, anchors as a
            descriptive statistic only).
Executor = first-token log-prob expected value over digits 0-10 (h2_base_vs_instruct
readout), plain completion for --style base, one user message for --style chat.

Outputs (HERE): h2b_parts/<judge>/<cell>_state.json (prompt history + objectives),
h2b_parts/<judge>/*.lp.npz (checkpoints), h2b_parts/<judge>/codex/ (every prompt + reply),
h2b_<judge>_scores_<cell>_{record,best}.npz, h2b_<judge>_report.json.

Run (one judge per process, one GPU; HOME pinned to /lfs, codex logged in there):
  NR_REPO=<repo> CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<g> \
    <env>/bin/python h2b_gepa_judge.py --judge gemma3_12b_pt --style base \
      --model-path <dir> --cells peer,nc,cw --rounds 3 --util .18 --max-num-seqs 16
  --fake  : no GPU, no Codex (hash scores, canned rewrites) — loop/plumbing test only.
  --codex-smoke : run one real decoder + proposer batch on fake scores, then exit.
"""
from __future__ import annotations

import argparse, hashlib, json, os, random, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402
try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import importlib.util  # noqa: E402

HERE = Path(__file__).resolve().parent


def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


H = _mod(HERE / "h2_base_vs_instruct.py", "h2b_h2")   # frames, loaders, readout, logprob table

N_DEV, N_TEACH, MIN_GAIN, SEED = 80, 24, 0.01, 20260911
SNIP, PROMPT_SNIP, BATCH, CODEX_PAR = 600, 160, 6, 2
STD_FLOOR, MIN_DISTINCT = H.SCORE_STD_FLOOR, H.MIN_DISTINCT
CODEX_MODEL = os.environ.get("H2B_CODEX_MODEL", "gpt-5.6-sol")
DOMAIN = {"cw": "short stories written to a prompt on a fiction community site",
          "peer": "abstracts of machine-learning papers submitted to a conference",
          "nc": "public comments submitted to U.S. federal agencies on proposed rules"}
JUDGE_DESC = {"base": ("a BASE language model that has NOT been instruction-tuned: it sees the "
                       "system text, the item and the criterion as one plain document and simply "
                       "continues the text after 'Answer (0-10 or NA): ' with a digit"),
              "chat": ("an instruction-tuned chat model that receives the system text, the item and "
                       "the criterion as one user message and answers with a digit")}
CODEX_LOG = None   # set in main: directory where every prompt/reply is kept


# ---- Codex (proposer + decoder) -----------------------------------------------
def codex(prompt, system, effort="medium", tag="call", timeout=900, retries=2):
    """One non-interactive Codex call; returns the assistant's last message (text)."""
    full = f"{system}\n\n{prompt}"
    waited = 0.0
    attempt = -1
    while True:
        attempt += 1
        if attempt > retries and waited == 0.0:
            break
        if attempt > retries + 40:   # usage-limit waits: up to ~10 h of 15-min sleeps
            break
        with tempfile.TemporaryDirectory(prefix="h2b_codex_") as td:
            out = Path(td) / "last.txt"
            cmd = ["codex", "exec", "--model", CODEX_MODEL, "-c", f'model_reasoning_effort="{effort}"',
                   "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral", "-C", td, "-o", str(out), "-"]
            try:
                p = subprocess.run(cmd, input=full, capture_output=True, text=True, timeout=timeout)
                txt = out.read_text() if out.exists() else ""
            except subprocess.TimeoutExpired:
                p, txt = None, ""
            if CODEX_LOG is not None:
                stamp = time.strftime("%H%M%S")
                (CODEX_LOG / f"{tag}_{stamp}_a{attempt}.prompt.txt").write_text(full)
                (CODEX_LOG / f"{tag}_{stamp}_a{attempt}.reply.txt").write_text(txt or (p.stdout[-3000:] if p else "TIMEOUT"))
            if txt.strip():
                return txt
            err = (p.stderr + p.stdout)[-600:] if p else "timeout"
            if "usage limit" in err.lower() or "rate limit" in err.lower():
                print(f"  codex USAGE LIMIT ({tag}); waiting 15 min (waited {waited / 60:.0f} min so far)", flush=True)
                time.sleep(900); waited += 900
                continue
            print(f"  codex retry {attempt} ({tag}): rc={getattr(p, 'returncode', None)} {err[-200:]!r}", flush=True)
            time.sleep(10 * (attempt + 1))
    return ""


def parse_json(s):
    if not s:
        return None
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s.strip(), flags=re.S)
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    for cand in (m.group(0), m.group(0).replace("\n", " ")):
        try:
            return json.loads(cand)
        except Exception:  # noqa: BLE001
            continue
    return None


def snippet(cell, text, extra):
    t = re.sub(r"\s+", " ", (text or "")).strip()[:SNIP]
    if cell == "cw" and extra:
        p = re.sub(r"\s+", " ", extra)[:PROMPT_SNIP]
        return "PROMPT: " + p + "\nSTORY: " + t
    return t


DECODER_SYS = ("You reconstruct unknown scoring criteria from examples. You never see a criterion itself, "
               "only texts and the scores a reader gave them. Do not run commands or read files; answer "
               "directly with the JSON requested.")


def decode_batch(cell, jobs, tag):
    """jobs: list of (key, [(snippet, score), ...]) -> {key: (name', definition')}."""
    parts = []
    for k, (key, teach) in enumerate(jobs, 1):
        ex = "\n\n".join(f"[score {s:.0f}/10]\n{t}" for t, s in teach)
        parts.append(f"=== TASK {k} ===\nA reader scored {DOMAIN[cell]} on ONE hidden criterion from 0 (not at all) "
                     f"to 10 (fully). {len(teach)} scored texts:\n\n{ex}")
    p = ("\n\n".join(parts) + f"\n\nFor EACH task infer the hidden criterion. Return ONLY JSON: "
         "{\"readings\": [{\"task\": <int>, \"name\": <short name>, \"definition\": <2-4 sentences a different reader "
         "could apply to a new text>}]}. Do not mention the scores or the specific texts.")
    d = parse_json(codex(p, DECODER_SYS, effort="low", tag=f"{tag}_decode"))
    out = {}
    for r in (d or {}).get("readings", []) if isinstance(d, dict) else []:
        try:
            k = int(r.get("task")); key = jobs[k - 1][0]
        except Exception:  # noqa: BLE001
            continue
        if r.get("definition"):
            out[key] = (str(r.get("name") or "criterion").strip()[:120], str(r["definition"]).strip())
    return out


PROPOSER_SYS = ("You improve the wording of scoring criteria so that a specific reader model applies them "
                "consistently and so that an outside observer could recover each criterion from that reader's "
                "scores alone. You never see outcome labels; you only see the reader's behaviour. Do not run "
                "commands or read files; answer directly with the JSON requested.")


def propose_batch(cell, style, jobs, tag):
    """jobs: list of (key, name, instr, stats, recon, worst, history) -> {key: new instruction}."""
    parts = []
    for k, (key, name, instr, stats, recon, worst, history) in enumerate(jobs, 1):
        hist = "\n".join(f"- round {h['round']}: objective {h['rho']:+.2f}{' (kept)' if h.get('kept') else ''}: "
                         f"{h['instr'][:200]}" for h in history[-4:]) or "(none)"
        rec = (f"An outside decoder that saw only the reader's scores inferred the criterion as:\n  NAME: {recon[0]}\n"
               f"  DEFINITION: {recon[1]}") if recon else "The decoder could not produce a reading (scores too uniform)."
        w = "\n\n".join(f"[reader {a}, reconstructed reading {b}]\n{t}" for t, a, b in worst) or "(none)"
        parts.append(f"=== TASK {k} ===\nCRITERION NAME (fixed): {name}\nCURRENT INSTRUCTION:\n{instr}\n\n"
                     f"READER BEHAVIOUR on {stats['n']} items: score std {stats['std']:.2f}, share NA {stats['na']:.2f}, "
                     f"modal value {stats['modal']} on {stats['modal_frac']:.0%} of items, {stats['n_distinct']} distinct values; "
                     f"recoverability objective (Spearman between the reader's scores under the instruction and under the "
                     f"decoder's reading, on unseen items) = {stats['rho']:+.2f}.\n\n{rec}\n\nITEMS where the reader and the "
                     f"reconstructed reading disagree most (HIGH/LOW = top/bottom third by rank):\n{w}\n\nPREVIOUS ATTEMPTS:\n{hist}")
    p = (f"DOMAIN: {DOMAIN[cell]}\nREADER MODEL: {JUDGE_DESC[style]}.\n\n" + "\n\n".join(parts) +
         "\n\nFor EACH task rewrite the instruction so that THIS reader model scores the criterion as named more "
         "consistently, uses the whole 0-10 range, and so that its scores reveal the criterion to an outside observer. "
         "Keep each criterion's meaning; do not change names; you may add scale anchors (what a 2, a 5, an 8 look like), "
         "clarify boundary cases, or restructure. Do not refer to specific items. At most 150 words per instruction. "
         "Return ONLY JSON: {\"rewrites\": [{\"task\": <int>, \"instruction\": <text>}]}.")
    d = parse_json(codex(p, PROPOSER_SYS, effort="medium", tag=f"{tag}_propose"))
    out = {}
    for r in (d or {}).get("rewrites", []) if isinstance(d, dict) else []:
        try:
            k = int(r.get("task")); key = jobs[k - 1][0]
        except Exception:  # noqa: BLE001
            continue
        if r.get("instruction"):
            out[key] = str(r["instruction"]).strip()
    return out


def run_batches(fn, jobs, *args, tag=""):
    """split jobs into BATCH-sized calls, <= CODEX_PAR concurrent; merge dicts."""
    chunks = [jobs[i:i + BATCH] for i in range(0, len(jobs), BATCH)]
    out = {}
    with ThreadPoolExecutor(max_workers=CODEX_PAR) as pool:
        for r in pool.map(lambda c: fn(*args, c[1], f"{tag}_b{c[0]}"), list(enumerate(chunks))):
            out.update(r)
    return out


# ---- executor -----------------------------------------------------------------
class Executor:
    def __init__(self, llm, sp, style, tab, ckdir, fake=False):
        self.llm, self.sp, self.style, self.tab, self.ckdir, self.fake = llm, sp, style, tab, ckdir, fake

    def _run(self, contents):
        if self.fake:
            v = np.array([(int(hashlib.md5(c.encode()).hexdigest()[:6], 16) % 11) for c in contents], float)
            return dict(v=v, amax=v.copy(), pna=np.zeros(len(v)), mass=np.ones(len(v)), massabs=np.ones(len(v)),
                        top=np.ones(len(v)), raw=np.array([str(int(x)) for x in v], dtype=object))
        if self.style == "base":
            outs = self.llm.generate(contents, self.sp, use_tqdm=False)
        else:
            outs = self.llm.chat([[{"role": "user", "content": c}] for c in contents], self.sp, use_tqdm=False)
        return H.lp_scores(outs, self.tab)

    def score(self, cell, rows, blocks, ck=None, log=None):
        k = len(blocks); per = max(1, H.CHUNK_PROMPTS // k)
        parts = {q: [] for q in H.PART_KEYS}; t0 = time.time(); done = 0
        for s in range(0, len(rows), per):
            f = (self.ckdir / f"{ck}_{s}.lp.npz") if ck else None
            if f is not None and f.exists():
                z = np.load(f, allow_pickle=True)
                for q in H.PART_KEYS:
                    parts[q].append(z[q])
                continue
            sub = rows[s:s + per]
            d = self._run([H.frame(cell, t, e, b) for (t, e) in sub for b in blocks])
            if f is not None:
                np.savez_compressed(f, **d)
            for q in H.PART_KEYS:
                parts[q].append(d[q])
            done += len(sub) * k
            if log:
                v = d["v"]; fin = np.isfinite(v)
                print(f"[{log}] items {min(s + per, len(rows))}/{len(rows)} {done / max(time.time() - t0, 1e-6):.1f} p/s "
                      f"na={(~fin).mean():.3f} std={np.std(v[fin]) if fin.any() else float('nan'):.2f}", flush=True)
        return {q: np.concatenate(parts[q]).reshape(len(rows), k) for q in H.PART_KEYS}


def degen_stats(v):
    fin = np.isfinite(v); x = v[fin]
    if len(x) == 0:
        return dict(n=int(len(v)), std=0.0, na=1.0, modal=None, modal_frac=1.0, n_distinct=0, degenerate=True)
    r = np.round(x).astype(int); vals, cnt = np.unique(r, return_counts=True)
    st = dict(n=int(len(v)), std=float(np.std(x)), na=float(1 - fin.mean()), modal=int(vals[np.argmax(cnt)]),
              modal_frac=float(cnt.max() / len(r)), n_distinct=int(len(vals)))
    st["degenerate"] = bool(st["std"] < STD_FLOOR or st["n_distinct"] < MIN_DISTINCT or st["na"] > .5)
    return st


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 20 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return 0.0, int(ok.sum())
    from scipy.stats import spearmanr
    return float(spearmanr(a[ok], b[ok]).correlation), int(ok.sum())


def ranks_third(v):
    out = np.array(["NA"] * len(v), dtype=object); ok = np.isfinite(v)
    if ok.sum() >= 3:
        r = np.empty(ok.sum()); r[np.argsort(v[ok], kind="stable")] = np.arange(ok.sum())
        q = r / max(ok.sum() - 1, 1)
        out[ok] = np.where(q >= 2 / 3, "HIGH", np.where(q < 1 / 3, "LOW", "MID"))
    return out


# ---- per-cell GEPA loop -------------------------------------------------------
def run_cell(cell, ex, style, D, crit, fit_rows, rounds, sdir, fake, judge):
    rng = random.Random(SEED + H.CELLS.index(cell))
    dev = sorted(rng.sample(range(len(fit_rows)), min(N_DEV, len(fit_rows))))
    dev_rows = [fit_rows[i] for i in dev]
    snips = [snippet(cell, D["texts"][i], D["extra"][i]) for i in dev]
    sp = sdir / f"{cell}_state.json"
    state = json.load(open(sp)) if sp.exists() else {
        "cell": cell, "judge": judge, "style": style, "dev_ids": [D["ids"][i] for i in dev], "n_dev": len(dev),
        "n_teach": N_TEACH, "min_gain": MIN_GAIN, "codex_model": CODEX_MODEL,
        "criteria": {n: {"record": i, "history": [], "best_round": None} for n, i in crit}}
    names = [n for n, _ in crit]

    def teach_sets(v):
        fin = np.flatnonzero(np.isfinite(v)); order = fin[np.argsort(v[fin], kind="stable")]
        lo, hi = list(order[:N_TEACH // 2]), list(order[-(N_TEACH // 2):])
        return hi[::-1] + lo, sorted(set(lo) | set(hi))

    def eval_instrs(rd, instrs, tag):
        blocks = [H.block(n, i) for n, i in zip(names, instrs)]
        M = ex.score(cell, dev_rows, blocks, ck=f"{cell}_r{rd}_{tag}_m")["v"]
        jobs, recon = [], {}
        for j, n in enumerate(names):
            v = M[:, j]
            if degen_stats(v)["degenerate"]:
                continue
            if fake:
                recon[n] = (n, f"fake reading of {n}"); continue
            order, _ = teach_sets(v); jobs.append((n, [(snips[i], float(v[i])) for i in order]))
        if jobs:
            recon.update(run_batches(decode_batch, jobs, cell, tag=f"{cell}_r{rd}_{tag}"))
        m2_blocks = [H.block(n, recon[n][1]) if n in recon else H.block(n, "(no reading)") for n in names]
        M2 = ex.score(cell, dev_rows, m2_blocks, ck=f"{cell}_r{rd}_{tag}_m2")["v"]
        entries = []
        for j, n in enumerate(names):
            v, v2 = M[:, j], M2[:, j]; st = degen_stats(v)
            if n not in recon:
                rho, nho, rho_all = 0.0, 0, 0.0
            else:
                _, teach_idx = teach_sets(v); hold = np.array([i for i in range(len(dev)) if i not in set(teach_idx)])
                rho, nho = spearman(v[hold], v2[hold]); rho_all, _ = spearman(v, v2)
            t1, t2 = ranks_third(v), ranks_third(v2); lv = {"LOW": 0, "MID": 1, "HIGH": 2}
            dis = [(i, abs(lv.get(t1[i], 1) - lv.get(t2[i], 1))) for i in range(len(dev)) if t1[i] != "NA" and t2[i] != "NA"]
            worst = [(snips[i][:400], t1[i], t2[i]) for i, d in sorted(dis, key=lambda x: -x[1])[:8] if d > 0]
            entries.append(dict(round=rd, tag=tag, instr=instrs[j], rho=rho, n_holdout=nho, rho_all=rho_all, stats=st,
                                recon=list(recon[n]) if n in recon else None, worst=worst,
                                m_mean=float(np.nanmean(v)) if np.isfinite(v).any() else None))
        return entries

    if not any(state["criteria"][n]["history"] for n in names):
        ents = eval_instrs(0, [i for _, i in crit], "rec")
        for n, e in zip(names, ents):
            e["kept"] = True; state["criteria"][n]["history"].append(e); state["criteria"][n]["best_round"] = 0
        json.dump(state, open(sp, "w"), indent=1)
        print(f"[{judge}/{cell}] round 0: mean rho {np.mean([e['rho'] for e in ents]):+.3f}, "
              f"degenerate {sum(e['stats']['degenerate'] for e in ents)}/24", flush=True)
    done_rounds = max(len(state["criteria"][n]["history"]) for n in names) - 1
    for rd in range(done_rounds + 1, rounds + 1):
        jobs = []
        for n, _ in crit:
            c = state["criteria"][n]; b = c["history"][c["best_round"]]
            jobs.append((n, n, b["instr"], dict(b["stats"], rho=b["rho"]), b["recon"], b["worst"], c["history"]))
        if fake:
            new = {n: state["criteria"][n]["history"][state["criteria"][n]["best_round"]]["instr"] + f" (fake rewrite r{rd})" for n in names}
        else:
            new = run_batches(propose_batch, jobs, cell, style, tag=f"{cell}_r{rd}")
        cands = [new.get(n) or state["criteria"][n]["history"][state["criteria"][n]["best_round"]]["instr"] for n in names]
        ents = eval_instrs(rd, cands, "cand"); kept = 0
        for n, e in zip(names, ents):
            c = state["criteria"][n]; b = c["history"][c["best_round"]]
            e["kept"] = bool(e["instr"] != b["instr"] and not e["stats"]["degenerate"] and e["rho"] > b["rho"] + MIN_GAIN)
            c["history"].append(e)
            if e["kept"]:
                c["best_round"] = len(c["history"]) - 1; kept += 1
        json.dump(state, open(sp, "w"), indent=1)
        best_mean = np.mean([state["criteria"][n]["history"][state["criteria"][n]["best_round"]]["rho"] for n in names])
        print(f"[{judge}/{cell}] round {rd}: proposals {len(new)}/24, cand mean rho {np.mean([e['rho'] for e in ents]):+.3f}, "
              f"kept {kept}/24, best mean rho {best_mean:+.3f}", flush=True)
    return state, dev


def main():
    global CODEX_LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True); ap.add_argument("--model-path", default=None)
    ap.add_argument("--style", choices=("base", "chat"), required=True)
    ap.add_argument("--cells", default="peer,nc,cw"); ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--util", type=float, default=0.85); ap.add_argument("--max-model-len", type=int, default=H.MAX_MODEL_LEN)
    ap.add_argument("--max-num-seqs", type=int, default=64); ap.add_argument("--eager", action="store_true")
    ap.add_argument("--fake", action="store_true"); ap.add_argument("--codex-smoke", action="store_true")
    ap.add_argument("--skip-final", action="store_true"); ap.add_argument("--skip-record-final", action="store_true")
    ap.add_argument("--tokenizer-mode", default="auto")
    ap.add_argument("--mistral", action="store_true", help="Mistral-Small-2501: mistral tokenizer/config/load formats")
    a = ap.parse_args()
    if a.mistral:
        a.tokenizer_mode = "mistral"
    H.MAX_MODEL_LEN = a.max_model_len
    cells = [c for c in a.cells.split(",") if c]
    sdir = HERE / "h2b_parts" / a.judge; sdir.mkdir(parents=True, exist_ok=True)
    CODEX_LOG = sdir / "codex"; CODEX_LOG.mkdir(exist_ok=True)
    data = {c: H.load_cell(c) for c in cells}; crit = {c: H.load_criteria(c) for c in cells}

    if a.codex_smoke:   # one real decoder + proposer batch on hash scores, then exit
        c = cells[0]; D = data[c]; rng = random.Random(SEED); dev = rng.sample(range(len(D["texts"])), N_DEV)
        snips = [snippet(c, D["texts"][i], D["extra"][i]) for i in dev]
        jobs = []
        for n, i in crit[c][:BATCH]:
            v = np.array([(int(hashlib.md5((n + s).encode()).hexdigest()[:6], 16) % 11) for s in snips], float)
            order = np.argsort(v); jobs.append((n, [(snips[k], float(v[k])) for k in list(order[-12:][::-1]) + list(order[:12])]))
        t0 = time.time(); rec = decode_batch(c, jobs, "smoke"); print(f"decode: {len(rec)}/{len(jobs)} readings in {time.time() - t0:.0f}s")
        for n, r in list(rec.items())[:2]:
            print("  ", n, "->", r)
        pj = [(n, n, i, dict(n=80, std=1.2, na=.05, modal=7, modal_frac=.4, n_distinct=6, rho=.12), rec.get(n), [(snips[0][:300], "HIGH", "LOW")], [])
              for n, i in crit[c][:BATCH]]
        t0 = time.time(); pr = propose_batch(c, a.style, pj, "smoke"); print(f"propose: {len(pr)}/{len(pj)} rewrites in {time.time() - t0:.0f}s")
        for n, r in list(pr.items())[:2]:
            print("  ", n, "->", r[:300])
        print("H2B_SMOKE_DONE"); return

    rep_path = HERE / f"h2b_{a.judge}_report.json"
    report = json.load(open(rep_path)) if rep_path.exists() else {}
    report.update(dict(judge=a.judge, style=a.style, model_path=a.model_path, rounds=a.rounds, n_dev=N_DEV, n_teach=N_TEACH,
                       min_gain=MIN_GAIN, seed=SEED, codex_model=CODEX_MODEL,
                       objective="Spearman(m, m') on held-out dev items; m = judge scores under the instruction, m' = judge "
                                 "scores under a Codex decoder's reading of 24 scored items (no labels anywhere)",
                       proposer=f"codex exec {CODEX_MODEL} (reflective rewrite from decoder reading + rank disagreements + degeneracy stats)",
                       readout="h2_base_vs_instruct.readout: grouped OOF 24-criterion bank AUC, per-criterion univariate, degeneracy, anchors (descriptive)",
                       started=report.get("started") or time.strftime("%Y-%m-%d %H:%M:%S")))
    report.setdefault("cells", {})

    tok = None; tab = {}
    if not a.fake:
        from transformers import AutoTokenizer
        mdir = H.resolve_model(a.model_path)
        tok = AutoTokenizer.from_pretrained(str(mdir)); tab, notes = H.cand_table(tok); report["candidate_tokens"] = notes
        F = H.Fitter(tok, a.style)
    fit = {}
    for c in cells:
        D = data[c]; blocks = [H.block(n, i) for n, i in crit[c]]
        if a.fake:
            fit[c] = [(t[:6000], e) for t, e in zip(D["texts"], D["extra"])]; continue
        longest = max(blocks, key=F.n_tok) + "\n" + ("reserve " * 220)   # room for <=150-word optimized instructions
        rows = []
        for t, e in zip(D["texts"], D["extra"]):
            tt, _cut, _n = F.fit(c, t, e, longest); rows.append((tt, e))
        fit[c] = rows
        print(f"[fit] {c}: items={len(rows)}", flush=True)

    llm = sp = None; used_before = 0
    if not a.fake:
        used_before = H.gpu_used_mb()
        from vllm import LLM, SamplingParams
        kw = dict(model=str(mdir), tokenizer=str(mdir), dtype="bfloat16", gpu_memory_utilization=a.util,
                  max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs, enforce_eager=a.eager,
                  enable_prefix_caching=True, tensor_parallel_size=1, seed=0, disable_log_stats=True,
                  trust_remote_code=True, max_logprobs=H.TOP_LOGPROBS, tokenizer_mode=a.tokenizer_mode)
        if H.is_multimodal(mdir):
            kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        if a.mistral:
            kw.update(config_format="mistral", load_format="mistral")
        llm = LLM(**kw); sp = SamplingParams(temperature=0.0, max_tokens=H.GEN_TOKENS, logprobs=H.TOP_LOGPROBS)
        print(f"[engine] {a.judge} loaded from {mdir}", flush=True)
    ex = Executor(llm, sp, a.style, tab, sdir, fake=a.fake)

    for c in cells:
        D = data[c]; names = [n for n, _ in crit[c]]
        state, dev = run_cell(c, ex, a.style, D, crit[c], fit[c], a.rounds, sdir, a.fake, a.judge)
        best = [state["criteria"][n]["history"][state["criteria"][n]["best_round"]]["instr"] for n in names]
        rc = report["cells"].setdefault(c, {})
        rc["gepa"] = {n: dict(best_round=state["criteria"][n]["best_round"],
                              rho_record=state["criteria"][n]["history"][0]["rho"],
                              rho_best=state["criteria"][n]["history"][state["criteria"][n]["best_round"]]["rho"],
                              record_degenerate=state["criteria"][n]["history"][0]["stats"]["degenerate"],
                              best_degenerate=state["criteria"][n]["history"][state["criteria"][n]["best_round"]]["stats"]["degenerate"],
                              changed=state["criteria"][n]["best_round"] != 0) for n in names}
        rc["gepa_summary"] = dict(mean_rho_record=float(np.mean([v["rho_record"] for v in rc["gepa"].values()])),
                                  mean_rho_best=float(np.mean([v["rho_best"] for v in rc["gepa"].values()])),
                                  n_changed=int(sum(v["changed"] for v in rc["gepa"].values())),
                                  n_record_degenerate=int(sum(v["record_degenerate"] for v in rc["gepa"].values())),
                                  n_best_degenerate=int(sum(v["best_degenerate"] for v in rc["gepa"].values())))
        rep_path.write_text(json.dumps(report, indent=1))
        if a.skip_final or a.fake:
            continue
        rng = random.Random(H.SEED + H.CELLS.index(c))
        arows, atags = H.build_anchors(D, [r[0] for r in fit[c]], rng)
        for tag, instrs in (("best", best), ("record", [i for _, i in crit[c]])):
            if tag == "record" and a.skip_record_final:
                continue
            blocks = [H.block(n, i) for n, i in zip(names, instrs)]
            M = ex.score(c, fit[c], blocks, ck=f"{c}_final_{tag}_main", log=f"{a.judge}/{c}/{tag}")
            A = ex.score(c, arows, blocks, ck=f"{c}_final_{tag}_anchors")
            np.savez_compressed(HERE / f"h2b_{a.judge}_scores_{c}_{tag}.npz", X=M["v"], X_digit_mass=M["mass"], X_pna=M["pna"],
                                ids=np.array(D["ids"], dtype=object), crit_names=np.array(names, dtype=object),
                                instrs=np.array(instrs, dtype=object), anchor_X=A["v"], anchor_tags=np.array(atags, dtype=object),
                                y=np.asarray(D["y"]).astype(int), groups=np.array(D["groups"], dtype=object))
            r = H.readout(M["v"], D["y"], D["groups"], names, A["v"], atags, M["raw"].ravel(),
                          extra={q: M[q] for q in ("amax", "pna", "mass", "massabs", "top")})
            r["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); rc[tag] = r
            print(f"H2B_CELL {a.judge}/{c}/{tag} bank_oof_auc={r['bank_oof_auc']:.4f} mean_uni={r['mean_univariate_validity']:.4f} "
                  f"degenerate={r['degenerate']} anchor_auc={r['anchor_auc']:.3f} na={r['na_rate']:.3f}", flush=True)
            rep_path.write_text(json.dumps(report, indent=1))
        if "best" in rc and "record" in rc:
            rc["delta_best_minus_record"] = dict(bank_oof_auc=rc["best"]["bank_oof_auc"] - rc["record"]["bank_oof_auc"],
                                                 mean_univariate_validity=rc["best"]["mean_univariate_validity"] - rc["record"]["mean_univariate_validity"])
            rep_path.write_text(json.dumps(report, indent=1))
    if llm is not None:
        H.free_llm(llm, used_before)
    print("H2B_DONE", flush=True)


if __name__ == "__main__":
    main()
