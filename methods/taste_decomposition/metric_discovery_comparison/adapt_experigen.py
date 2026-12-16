"""ExperiGen adapter -- a REIMPLEMENTATION (Sengupta et al. 2026, arXiv 2602.07983; no code
released), for the metric-discovery head-to-head, plan §5.4.

What the paper describes and what is kept here:
  * a Generator proposes hypotheses about what separates the labelled classes;
  * an Experimenter tests each hypothesis on the training data and returns feedback;
  * T = 4 rounds; the Generator sees the previous rounds' hypotheses with their test results;
  * significance = a Bonferroni-corrected coefficient at p < .05 in a MULTIVARIATE logistic
    regression on the hypothesis-derived features (the paper's own definition, which is also
    the one its benchmark reports).
What the paper leaves undisclosed and what we fix and disclose (plan §5.4): K = 30
hypotheses per round and N = 300 annotated training rows per hypothesis test.
What is replaced (recorded in cost.json): the Experimenter's free-form code execution in a
persistent kernel is replaced by ONE fixed procedure -- annotate N stratified training rows
with the matched LLM for each hypothesis (yes/no), then fit the multivariate logistic
regression and report a likelihood-ratio p-value per hypothesis.  The mandatory fidelity gate
on HypoBench's deceptive-reviews set (plan §5.4) is a separate step and is NOT claimed here.

Output contract as for every adapter: out/experigen/<task>/criteria.jsonl (+ cost.json), the
significant hypotheses first and the rest after, each carrying its p-value.
"""
from __future__ import annotations
import argparse, json, math, os, random, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("MD_OUT", str(HERE / "out")))
SYSTEM = "experigen" + os.environ.get("MD_TAG", "")

GEN_PROMPT = """You are a scientist studying what makes a text receive the outcome "{pos}" rather than "{neg}" in one community.

{history}Here are labelled examples:
{examples}

Propose {k} DIFFERENT, testable hypotheses. Each must be a property that a reader could check on a single text with a yes/no answer, and must not restate the outcome.
{feedback_instr}Answer with exactly {k} lines, each formatted:
<short name, at most six words> | <one yes/no question a reader can answer about a text>"""

ANNOT_PROMPT = """TEXT:
{text}

QUESTION: {q}

Answer with exactly one word: yes or no."""


def strip_think(t):
    return re.sub(r"<think>.*?</think>", "", t or "", flags=re.S).strip()


class LLM:
    def __init__(self, base_url, model):
        from openai import OpenAI
        self.c = OpenAI(base_url=base_url, api_key="EMPTY", timeout=600)
        self.model, self.calls, self.ptok, self.ctok, self.errors = model, 0, 0, 0, 0

    def __call__(self, prompt, max_tokens=800, temperature=0.7, think=True):
        try:
            r = self.c.chat.completions.create(model=self.model, max_tokens=max_tokens, temperature=temperature,
                                               messages=[{"role": "user", "content": prompt}],
                                               extra_body={"chat_template_kwargs": {"enable_thinking": bool(think)}})
        except Exception as e:
            self.errors += 1
            return ""
        self.calls += 1; self.ptok += r.usage.prompt_tokens; self.ctok += r.usage.completion_tokens
        return strip_think(r.choices[0].message.content)


def parse_hyps(txt, k):
    out = []
    for line in (txt or "").splitlines():
        line = re.sub(r"^\s*[-*\d.)]+\s*", "", line.strip())
        if "|" not in line:
            continue
        name, q = line.split("|", 1)
        name, q = name.strip().strip("*"), q.strip()
        if 2 <= len(name) <= 120 and len(q) > 12:
            out.append({"name": name[:120], "description": q[:400]})
        if len(out) >= k:
            break
    return out


def lr_pvalues(F, y):
    """Multivariate logistic regression; likelihood-ratio p-value per feature (1 df)."""
    from scipy.stats import chi2
    def ll(X):
        if X.shape[1] == 0:
            p = y.mean(); return float(np.sum(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)))
        m = LogisticRegression(C=1e6, max_iter=2000).fit(X, y)
        p = np.clip(m.predict_proba(X)[:, 1], 1e-9, 1 - 1e-9)
        return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
    full = ll(F); coefs = LogisticRegression(C=1e6, max_iter=2000).fit(F, y).coef_[0]
    ps = []
    for j in range(F.shape[1]):
        red = ll(np.delete(F, j, axis=1))
        ps.append(float(chi2.sf(max(0.0, 2 * (full - red)), df=1)))
    return np.array(ps), coefs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--base-url", default=os.environ.get("MD_BASE_URL", "http://127.0.0.1:8391/v1"))
    ap.add_argument("--model", default=os.environ.get("MD_MODEL", "qwen3-32b"))
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--n-annot", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20260922)
    a = ap.parse_args()

    t0 = time.time()
    rows = [json.loads(l) for l in open(OUT / "inputs" / f"{a.task}.jsonl", encoding="utf-8")]
    meta = json.load(open(OUT / "inputs" / f"{a.task}.meta.json"))
    pos, neg = meta["class_names"]["1"], meta["class_names"]["0"]
    rng = random.Random(a.seed)
    # stratified annotation sample, fixed for the whole run so features are comparable across rounds
    P = [r for r in rows if r["y"] == 1]; Nn = [r for r in rows if r["y"] == 0]
    rng.shuffle(P); rng.shuffle(Nn)
    half = a.n_annot // 2
    sample = P[:half] + Nn[:half]; rng.shuffle(sample)
    y = np.array([r["y"] for r in sample], dtype=float)
    llm = LLM(a.base_url, a.model)
    outdir = OUT / SYSTEM / a.task; outdir.mkdir(parents=True, exist_ok=True)

    def fmt_examples(k=8):
        ex = rng.sample(P, min(k // 2, len(P))) + rng.sample(Nn, min(k // 2, len(Nn))); rng.shuffle(ex)
        return "\n\n".join(f"[{i+1}] OUTCOME: {pos if r['y']==1 else neg}\n{r['text'][:600]}" for i, r in enumerate(ex))

    def annotate(q):
        with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
            outs = list(ex.map(lambda r: llm(ANNOT_PROMPT.format(text=r["text"][:2500], q=q), max_tokens=5, temperature=0.0, think=False), sample))
        return np.array([1.0 if o.strip().lower().startswith("y") else 0.0 for o in outs])

    all_h, history = [], ""
    for t in range(1, a.rounds + 1):
        fb = ("Hypotheses that tested as significant in earlier rounds are marked SIGNIFICANT; refine or extend those and "
              "replace the ones marked NOT SIGNIFICANT with genuinely different ideas.\n") if history else ""
        prompt = GEN_PROMPT.format(pos=pos, neg=neg, history=history, examples=fmt_examples(), k=a.k, feedback_instr=fb)
        hyps = parse_hyps(llm(prompt, max_tokens=3000), a.k)
        if len(hyps) < a.k // 2:  # one retry without the reasoning block, which is where long-history rounds lose the format
            hyps = hyps or parse_hyps(llm(prompt, max_tokens=1500, think=False), a.k)
        if not hyps:
            print(f"round {t}: generator returned nothing parseable after retry", flush=True); continue
        feats = [annotate(h["description"]) for h in hyps]
        F = np.column_stack(feats)
        keep = [j for j in range(F.shape[1]) if 0.02 < F[:, j].mean() < 0.98]  # drop constant features
        if keep:
            ps, coefs = lr_pvalues(F[:, keep], y)
            alpha = 0.05 / len(keep)
            for jj, j in enumerate(keep):
                hyps[j].update(p=float(ps[jj]), coef=float(coefs[jj]), significant=bool(ps[jj] < alpha), round=t,
                               rate=float(F[:, j].mean()))
        for j in range(F.shape[1]):
            if "p" not in hyps[j]:
                hyps[j].update(p=1.0, coef=0.0, significant=False, round=t, rate=float(F[:, j].mean()))
        all_h += hyps
        n_sig = sum(h["significant"] for h in hyps)
        history = "Earlier hypotheses and their test results:\n" + "\n".join(
            f"- {h['name']}: {h['description']} -> {'SIGNIFICANT' if h['significant'] else 'NOT SIGNIFICANT'} (p={h['p']:.3g})"
            for h in all_h[-2 * a.k:]) + "\n\n"
        print(f"round {t}: {len(hyps)} hypotheses, {n_sig} significant at Bonferroni {0.05/max(len(keep),1):.4f}; calls {llm.calls}", flush=True)

    # final multivariate test over everything proposed (the paper's readout), de-duplicated by description
    seen, final = set(), []
    for h in all_h:
        k = h["description"].lower()
        if k not in seen:
            seen.add(k); final.append(h)
    final.sort(key=lambda h: (not h["significant"], h["p"]))
    with open(outdir / "criteria.jsonl", "w", encoding="utf-8") as fh:
        for h in final:
            fh.write(json.dumps({"name": h["name"], "description": h["description"], "source": SYSTEM,
                                 "p": h["p"], "significant": h["significant"], "round": h["round"]}) + "\n")
    json.dump({"system": SYSTEM, "task": a.task, "model": a.model,
               "implementation": "reimplementation (no public code): Generator/Experimenter loop with T rounds and feedback; "
                                 "the Experimenter's free-form code is replaced by a fixed annotate-then-multivariate-logistic procedure "
                                 "with likelihood-ratio p-values; K and N fixed and disclosed; fidelity gate on HypoBench NOT run in this adapter",
               "settings": {"rounds": a.rounds, "K": a.k, "N_annotated": len(sample), "seed": a.seed,
                            "reasoning": "thinking ON for generation, OFF for annotation"},
               "n_hypotheses": len(final), "n_significant": int(sum(h["significant"] for h in final)),
               "llm_calls": llm.calls, "llm_errors": llm.errors, "prompt_tokens": llm.ptok, "completion_tokens": llm.ctok,
               "wall_clock_sec": round(time.time() - t0, 1)}, open(outdir / "cost.json", "w"), indent=1)
    print(f"{SYSTEM} {a.task}: {len(final)} hypotheses, {sum(h['significant'] for h in final)} significant, {llm.calls} calls, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
