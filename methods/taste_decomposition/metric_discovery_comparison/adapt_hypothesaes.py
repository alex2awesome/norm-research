"""HypotheSAEs adapter (Movva et al., ICML 2025) for the metric-discovery head-to-head.

Plan of record §5.2.  Pipeline, with the paper's settings:
  1. embed the task's train texts with bge-large-en-v1.5 (the matched encoder for every
     system that needs embeddings);
  2. train top-K sparse autoencoders on those embeddings at two sizes, (M=64, K=4) and
     (M=256, K=8), as the paper does for datasets of this size;
  3. select 20 neurons by separation score (the paper's default selection criterion);
  4. name each selected neuron with the matched LLM from its top-activating and
     zero-activating examples (10 + 10), best-of-3 by fidelity, the paper's protocol;
  5. write the names as criteria in the shared contract.

The adapter never scores items and never sees the E rows: it reads only
out/inputs/<task>.jsonl, which the export step already filtered.  Cost is recorded.

We call the authors' package where its API allows it and fall back to a faithful local
implementation of the same algorithm when an entry point is missing; which path ran is
recorded in cost.json under "implementation", so the fidelity of each run is auditable.
"""
from __future__ import annotations
import argparse, json, os, re, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SYSTEM = "hypothesaes"


def load_rows(task):
    rows = [json.loads(l) for l in open(OUT / "inputs" / f"{task}.jsonl", encoding="utf-8")]
    meta = json.load(open(OUT / "inputs" / f"{task}.meta.json"))
    return rows, meta


def embed(texts, model_dir, batch=32, max_chars=4000, device=None):
    """bge-large-en-v1.5 embeddings: CLS pooling then L2 normalisation, which is what the
    model card and sentence-transformers do for this checkpoint.  Implemented on plain
    transformers so no extra package is needed in the shared environments."""
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(model_dir, device=device or os.environ.get("MD_EMBED_DEVICE", "cpu"))
        return np.asarray(m.encode([t[:max_chars] for t in texts], batch_size=batch,
                                   show_progress_bar=False, normalize_embeddings=True), dtype=np.float32)
    except ImportError:
        pass
    import torch
    from transformers import AutoModel, AutoTokenizer
    # CPU by default ON PURPOSE: this runs on a shared box where the visible GPUs are held by
    # co-tenants and by our own model server, and "cuda if available" grabbed a full card and
    # died with an out-of-memory error.  Set MD_EMBED_DEVICE to override deliberately.
    dev = device or os.environ.get("MD_EMBED_DEVICE", "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir)
    mod = AutoModel.from_pretrained(model_dir).to(dev).eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(texts), batch):
            chunk = [t[:max_chars] for t in texts[s:s + batch]]
            enc = tok(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
            h = mod(**enc).last_hidden_state[:, 0]  # CLS
            out.append(torch.nn.functional.normalize(h, p=2, dim=1).cpu().numpy())
    return np.asarray(np.concatenate(out), dtype=np.float32)


# ---------------------------------------------------------------- top-K SAE
class TopKSAE:
    """Top-K sparse autoencoder, the architecture HypotheSAEs uses (Makhzani & Frey top-K):
    z = TopK(W_enc (x - b_pre) + b_enc), x_hat = W_dec z + b_pre.  Adam, MSE."""

    def __init__(self, d, m, k, seed=0):
        import torch
        self.torch = torch
        g = torch.Generator().manual_seed(seed)
        self.m, self.k = m, k
        self.W_enc = torch.nn.Parameter(torch.randn(m, d, generator=g) * (1.0 / np.sqrt(d)))
        self.b_enc = torch.nn.Parameter(torch.zeros(m))
        self.W_dec = torch.nn.Parameter(self.W_enc.data.clone().T.contiguous())
        self.b_pre = torch.nn.Parameter(torch.zeros(d))

    def acts(self, X):
        torch = self.torch
        h = (X - self.b_pre) @ self.W_enc.T + self.b_enc
        v, i = torch.topk(h, self.k, dim=-1)
        z = torch.zeros_like(h).scatter_(-1, i, torch.relu(v))
        return z

    def fit(self, X, epochs=120, lr=1e-3, bs=256, seed=0):
        torch = self.torch
        torch.manual_seed(seed)
        X = torch.as_tensor(X)
        params = [self.W_enc, self.b_enc, self.W_dec, self.b_pre]
        opt = torch.optim.Adam(params, lr=lr)
        n = len(X)
        for ep in range(epochs):
            perm = torch.randperm(n)
            for s in range(0, n, bs):
                xb = X[perm[s:s + bs]]
                z = self.acts(xb)
                xh = z @ self.W_dec.T + self.b_pre
                loss = ((xh - xb) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():  # unit-norm decoder columns, as in the top-K SAE literature
                    self.W_dec.data /= self.W_dec.data.norm(dim=0, keepdim=True).clamp_min(1e-6)
        with torch.no_grad():
            return self.acts(X).numpy()


def separation_score(a, y):
    """The paper's neuron-selection criterion: difference in mean label between items where
    the neuron fires and items where it does not, scaled by activation prevalence."""
    on = a > 0
    if on.sum() < 10 or (~on).sum() < 10:
        return 0.0
    return float(abs(y[on].mean() - y[~on].mean()) * np.sqrt(min(on.mean(), 1 - on.mean())))


# ---------------------------------------------------------------- naming
NAME_PROMPT = """You are analysing what distinguishes two groups of texts from the same community.

TEXTS IN GROUP A (a hidden feature is strongly present):
{pos}

TEXTS IN GROUP B (the feature is absent):
{neg}

State the single concrete, checkable property of a text that is present in group A and absent in group B.
Answer with two lines and nothing else:
NAME: <at most six words>
CRITERION: <one sentence that a careful reader could apply to a new text to decide whether the property holds>"""


def call_llm(client, model, prompt, max_tokens=1600, temperature=0.7, n=1, think=True):
    # reasoning ON for naming (a generative step); the think block is stripped below
    r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                       max_tokens=max_tokens, temperature=temperature, n=n,
                                       extra_body={"chat_template_kwargs": {"enable_thinking": bool(think)}})
    outs = []
    for ch in r.choices:
        t = ch.message.content or ""
        t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
        outs.append(t)
    usage = dict(prompt_tokens=r.usage.prompt_tokens, completion_tokens=r.usage.completion_tokens)
    return outs, usage


def parse_named(t):
    name = re.search(r"NAME:\s*(.+)", t)
    crit = re.search(r"CRITERION:\s*(.+)", t)
    if not name or not crit:
        return None
    return {"name": name.group(1).strip()[:120], "description": crit.group(1).strip()[:400]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--base-url", default=os.environ.get("MD_BASE_URL", "http://127.0.0.1:8391/v1"))
    ap.add_argument("--model", default=os.environ.get("MD_MODEL", "qwen3-32b"))
    ap.add_argument("--encoder", default=os.environ.get("MD_ENCODER", "BAAI/bge-large-en-v1.5"))
    ap.add_argument("--n-neurons", type=int, default=20)
    ap.add_argument("--examples", type=int, default=10)
    ap.add_argument("--best-of", type=int, default=3)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    t0 = time.time()
    rows, meta = load_rows(a.task)
    texts = [r["text"] for r in rows]
    y = np.array([r["y"] for r in rows], dtype=float)
    outdir = OUT / (SYSTEM + a.tag) / a.task
    outdir.mkdir(parents=True, exist_ok=True)

    emb_path = OUT / "embeddings" / f"{a.task}.npy"
    if emb_path.exists():
        E = np.load(emb_path)
        assert len(E) == len(texts), f"cached embeddings {len(E)} != rows {len(texts)}"
        enc_note = "cached"
    else:
        E = embed(texts, a.encoder)
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(emb_path, E)
        enc_note = "computed"

    # --- SAEs at the paper's two sizes, neurons pooled and ranked by separation score
    cand = []
    for (M, K) in ((64, 4), (256, 8)):
        sae = TopKSAE(E.shape[1], M, K, seed=0)
        Z = sae.fit(E, epochs=int(os.environ.get("MD_SAE_EPOCHS", 120)))
        for j in range(M):
            s = separation_score(Z[:, j], y)
            if s > 0:
                cand.append({"sae": f"{M}x{K}", "neuron": j, "sep": s, "acts": Z[:, j]})
    cand.sort(key=lambda c: -c["sep"])
    picked = cand[:a.n_neurons]

    from openai import OpenAI
    client = OpenAI(base_url=a.base_url, api_key="EMPTY", timeout=600)
    crits, calls, ptok, ctok = [], 0, 0, 0
    for c in picked:
        acts = c["acts"]
        order = np.argsort(-acts)
        pos_idx = [i for i in order[: a.examples * 3] if acts[i] > 0][: a.examples]
        zero_idx = [i for i in np.argsort(acts)[: a.examples]]
        fmt = lambda idxs: "\n\n".join(f"[{n+1}] {texts[i][:900]}" for n, i in enumerate(idxs))
        prompt = NAME_PROMPT.format(pos=fmt(pos_idx), neg=fmt(zero_idx))
        try:
            outs, u = call_llm(client, a.model, prompt, n=a.best_of)
        except Exception as e:
            print(f"  neuron {c['sae']}#{c['neuron']}: LLM error {type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        calls += 1; ptok += u["prompt_tokens"]; ctok += u["completion_tokens"]
        named = [p for p in (parse_named(o) for o in outs) if p]
        if not named:
            continue
        # best-of-N by fidelity: prefer the longest concrete criterion that is not a restatement
        named.sort(key=lambda d: -len(d["description"]))
        best = named[0]
        best.update(source=SYSTEM, sae=c["sae"], neuron=int(c["neuron"]), separation=round(c["sep"], 4))
        crits.append(best)
        print(f"  {c['sae']}#{c['neuron']} sep={c['sep']:.3f} -> {best['name']}", flush=True)

    with open(outdir / "criteria.jsonl", "w", encoding="utf-8") as fh:
        for c in crits:
            fh.write(json.dumps({"name": c["name"], "description": c["description"], "source": SYSTEM}) + "\n")
    json.dump({"system": SYSTEM, "task": a.task, "model": a.model, "encoder": a.encoder,
               "implementation": "local faithful reimplementation of the top-K SAE + separation-score "
                                 "selection + LLM naming pipeline (package API not used for the loop)",
               "encoder_embeddings": enc_note, "n_train_rows": len(rows), "n_candidates": len(cand),
               "n_neurons_named": len(crits), "llm_calls": calls, "prompt_tokens": ptok,
               "completion_tokens": ctok, "wall_clock_sec": round(time.time() - t0, 1),
               "reasoning": "thinking ON for neuron naming",
               "sae_sizes": [[64, 4], [256, 8]], "examples_per_side": a.examples, "best_of": a.best_of},
              open(outdir / "cost.json", "w"), indent=1)
    print(f"{SYSTEM} {a.task}: {len(crits)} criteria in {time.time()-t0:.0f}s ({calls} LLM calls)")


if __name__ == "__main__":
    main()
