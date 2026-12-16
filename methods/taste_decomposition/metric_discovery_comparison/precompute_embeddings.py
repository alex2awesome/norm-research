"""Pre-compute bge-large embeddings for every exported task on CPU, so the HypotheSAEs
runs do not pay for them inside the chain.  Atomic writes (a temp file that already ends in
.npy, then rename) so a concurrent chain run never reads a partial file."""
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from adapt_hypothesaes import embed
OUT = Path(__file__).parent / "out"
(OUT / "embeddings").mkdir(parents=True, exist_ok=True)
tasks = sorted(p.stem for p in (OUT / "inputs").glob("*.jsonl"))
for t in tasks:
    dst = OUT / "embeddings" / f"{t}.npy"
    if dst.exists():
        print(f"{t}: cached", flush=True); continue
    rows = [json.loads(l) for l in open(OUT / "inputs" / f"{t}.jsonl", encoding="utf-8")]
    t0 = time.time()
    E = embed([r["text"] for r in rows], os.environ.get("MD_ENCODER", "BAAI/bge-large-en-v1.5"), device="cpu")
    tmp = OUT / "embeddings" / f".{t}.partial.npy"     # ends in .npy so np.save does not rename it
    np.save(tmp, E)
    os.replace(tmp, dst)
    print(f"{t}: {E.shape} in {time.time()-t0:.0f}s", flush=True)
print("all embeddings done")
