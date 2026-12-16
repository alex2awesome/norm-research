"""HypotheSAEs through the AUTHORS' PACKAGE (hypothesaes 2.0.1), replacing the approximate
reimplementation in adapt_hypothesaes.py for the matched arm.

The audit of 2026-09-22 found three differences between the reimplementation and the package:
selection (package: mean target over the top-100 activations minus mean over zero
activations, ranked by |score|), SAE training (package: lr 5e-4, batch 512, aux-K dead-neuron
revival, early stopping), and interpretation (package: n candidates scored for FIDELITY on
100 top/zero examples by an annotation call, best kept).  This adapter uses the package for
all three.  What stays ours: the inputs (out/inputs/<task>.jsonl), the encoder (bge-large,
cached in out/embeddings), the matched LLM (Qwen3-32B via OPENAI_BASE_URL, which the package
honours), the 20-neuron budget, and the output contract.

Two stages, because the LLM is the scarce resource:
  --stage 1   CPU only: train the two SAEs, select 20 neurons, sample the example sets;
              writes out/hypothesaes_pkg/<task>/stage1.json
  --stage 2   LLM: interpret + fidelity-score with the package's NeuronInterpreter;
              writes criteria.jsonl + cost.json in the shared contract.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("MD_OUT", str(HERE / "out")))
SYSTEM = "hypothesaes_pkg" + os.environ.get("MD_TAG", "")  # MD_TAG=_dev8b keeps development passes out of the primary arm
SAE_SIZES = ((64, 4), (256, 8))
N_SELECT = 20


def load_task(task):
    rows = [json.loads(l) for l in open(OUT / "inputs" / f"{task}.jsonl", encoding="utf-8")]
    E = np.load(OUT / "embeddings" / f"{task}.npy")
    assert len(E) == len(rows), (len(E), len(rows))
    meta = json.load(open(OUT / "inputs" / f"{task}.meta.json"))
    return [r["text"] for r in rows], np.array([r["y"] for r in rows], dtype=float), E, meta


def stage1(task):
    from hypothesaes.quickstart import train_sae
    from hypothesaes.select_neurons import select_neurons
    from hypothesaes.interpret_neurons import sample_top_zero
    texts, y, E, meta = load_task(task)
    t0 = time.time()
    acts, tags = [], []
    for (M, K) in SAE_SIZES:
        sae = train_sae(E, M, K, show_progress=False)  # package defaults: lr 5e-4, batch 512, aux-K, early stop
        A = sae.get_activations(E, show_progress=False)
        A = A.cpu().numpy() if hasattr(A, "cpu") else np.asarray(A)
        acts.append(A); tags += [(M, K, j) for j in range(M)]
    A = np.concatenate(acts, axis=1)  # both SAE sizes pooled, then one selection -- recorded
    idx, scores = select_neurons(A, y, N_SELECT, method="separation_score", classification=True)
    sel = []
    for i, s in zip(idx, scores):
        ex = sample_top_zero(texts, A, int(i), n_examples=20, max_words_per_example=256, random_seed=0)
        sel.append({"neuron": int(i), "sae": f"{tags[i][0]}x{tags[i][1]}", "local_index": int(tags[i][2]),
                    "separation_score": float(s), "examples": ex})
    d = OUT / SYSTEM / task; d.mkdir(parents=True, exist_ok=True)
    np.save(d / "activations_selected.npy", A[:, idx])
    json.dump({"task": task, "selected": sel, "n_train_rows": len(texts), "sae_sizes": list(SAE_SIZES),
               "selection": "package select_neurons(method='separation_score', classification=True) over the pooled activations of both SAEs",
               "package": "hypothesaes 2.0.1 train_sae defaults", "seconds": round(time.time() - t0, 1)},
              open(d / "stage1.json", "w"), indent=1)
    print(f"{task}: stage 1 done in {time.time()-t0:.0f}s; top separation {scores[0]:+.3f}, 20th {scores[-1]:+.3f}", flush=True)


def stage2(task, model, n_candidates=3):
    """Interpretation + fidelity scoring through the package, pointed at our server via
    OPENAI_BASE_URL / OPENAI_KEY_SAE."""
    from hypothesaes.interpret_neurons import NeuronInterpreter, InterpretConfig, ScoringConfig, LLMConfig, SamplingConfig
    texts, y, E, meta = load_task(task)
    src = OUT / "hypothesaes_pkg" / task          # stage-1 artefacts are model-independent: always the untagged dir
    d = OUT / SYSTEM / task; d.mkdir(parents=True, exist_ok=True)   # outputs go to the (possibly tagged) system dir
    s1 = json.load(open(src / "stage1.json"))
    A = np.load(src / "activations_selected.npy")
    t0 = time.time()
    interp = NeuronInterpreter(interpreter_model=model, annotator_model=model, n_workers_interpretation=4, n_workers_annotation=8)
    cfg = InterpretConfig(sampling=SamplingConfig(n_examples=20), llm=LLMConfig(temperature=0.7, max_output_tokens=200),
                          n_candidates=n_candidates)
    interps = interp.interpret_neurons(texts, A, neuron_indices=list(range(A.shape[1])), config=cfg)
    scored = interp.score_interpretations(texts, A, interpretations=interps, config=ScoringConfig(n_examples=100))
    # package return types: interpret_neurons -> {neuron: [candidate str, ...]};
    # score_interpretations -> {neuron: {candidate str: {"recall","precision","f1","correlation"}}}
    crits = []
    for k, nsel in enumerate(s1["selected"]):
        metrics = scored.get(k) or {}
        cands = interps.get(k) or []
        if not cands:
            continue
        if metrics:
            text, m = max(metrics.items(), key=lambda kv: kv[1].get("f1", 0.0))
            f1 = float(m.get("f1", 0.0))
        else:
            text, f1 = cands[0], None
        crits.append({"name": text[:60], "description": text[:400], "source": SYSTEM,
                      "neuron": nsel["neuron"], "sae": nsel["sae"], "fidelity": f1})
    with open(d / "criteria.jsonl", "w", encoding="utf-8") as fh:
        for c in crits:
            fh.write(json.dumps({"name": c["name"], "description": c["description"], "source": SYSTEM}) + "\n")
    json.dump({"system": SYSTEM, "task": task, "model": model, "implementation": "authors' package for SAE, selection, interpretation and fidelity scoring",
               "n_criteria": len(crits), "n_candidates": n_candidates, "fidelity": [c["fidelity"] for c in crits],
               "wall_clock_sec": round(time.time() - t0, 1)}, open(d / "cost.json", "w"), indent=1)
    print(f"{task}: stage 2 done, {len(crits)} criteria in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*")
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--model", default=os.environ.get("MD_MODEL", "qwen3-32b"))
    a = ap.parse_args()
    tasks = a.tasks or sorted(p.stem for p in (OUT / "inputs").glob("*.jsonl") if (OUT / "embeddings" / f"{p.stem}.npy").exists())
    for t in tasks:
        d = OUT / SYSTEM / t
        if a.stage == 1 and (d / "stage1.json").exists():
            print(f"{t}: stage 1 cached"); continue
        if a.stage == 2 and (d / "criteria.jsonl").exists():
            print(f"{t}: stage 2 cached"); continue
        try:
            (stage1 if a.stage == 1 else lambda t: stage2(t, a.model))(t)
        except Exception as e:
            print(f"{t}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
