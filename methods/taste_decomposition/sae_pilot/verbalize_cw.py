#!/usr/bin/env python3
"""SAE-pilot stage C (2026-09-02): verbalize the top gap-carrying features.

For each surviving feature (corrected double-residual screen, v2), build a
contrast packet: 10 top-activating vs 10 zero-activation stories MATCHED on
the bank's own OOF score decile (so the describer cannot succeed by
re-describing bank criteria) and on length decile (so it cannot succeed with
"longer stories"). GLM (z.ai subscription, glm-5.2) is asked what
distinguishes the sets and to state it as a scoreable criterion.

EXPLORATORY. Output: sae_verbalizations_cw.json — candidate criteria for the
stage-D transfer test.
"""
import json
import sys
import importlib.util
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
FUS = HERE.parent / "fusion"
TOPN = 12
KEY = open(Path.home() / ".z-ai-api-key.txt").read().strip()
URL = "https://api.z.ai/api/anthropic/v1/messages"

PROMPT = """You are analyzing what an 8B preference model learned about short fiction that a bank of 144 stated criteria does NOT capture.

Below are two sets of stories from r/WritingPrompts. SET A strongly activates one specific internal feature of the model; SET B does not activate it at all. The two sets are MATCHED on overall predicted quality and on length, so the difference is NOT general quality, and NOT length.

SET A (feature active):
{seta}

SET B (feature inactive):
{setb}

Task:
1. State the single most specific property that distinguishes SET A from SET B. Be concrete about craft (voice, structure, stance, rhythm, imagery, relation to the prompt), not generic quality words.
2. Restate it as a scoreable criterion: one name (<=8 words) and one instruction beginning "Score 0-10 how far the story ..." that a judge could apply to any story.
3. Rate your own confidence 0-10 that the property you named is real rather than noise.

Answer as JSON: {{"property": "...", "name": "...", "instruction": "...", "confidence": N}}"""


def _mod(p, a):
    spec = importlib.util.spec_from_file_location(a, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[a] = m
    spec.loader.exec_module(m)
    return m


def glm(prompt):
    body = json.dumps({
        "model": "glm-5.2", "max_tokens": 900,
        "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "x-api-key": KEY, "anthropic-version": "2023-06-01",
        "content-type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=180).read())
    return "".join(b.get("text", "") for b in r["content"])


def main():
    F = np.load(HERE / "sae_features_cw.npy")
    v2 = json.load(open(HERE / "sae_screen_cw_v2.json"))
    F2 = _mod(FUS / "f2_deconf.py", "f2_deconf_v")
    meta, ids_E, y, groups, dense, _ = F2.load_E("cw_community")
    a = F2.F2C.ADAPTERS["cw_community"]()
    bank, _n, _j = F2.align("cw_community", a, ids_E, y, groups)
    y = np.asarray(y).astype(int)
    groups = np.asarray([str(g) for g in groups])
    Bf = np.nan_to_num(bank, nan=np.nanmedian(bank))
    p_bank = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(Bf, y, groups):
        lr = LogisticRegression(max_iter=3000, C=.5).fit(Bf[tr], y[tr])
        p_bank[te] = lr.predict_proba(Bf[te])[:, 1]

    df = pd.read_csv(HERE.parent / "closure/cw_community/cw_honest_population.csv")
    tmap = dict(zip(df["id"].astype(str), df["text"].astype(str)))
    texts = [tmap[str(i)] for i in ids_E]
    lens = np.array([len(t) for t in texts])
    qdec = np.digitize(p_bank, np.quantile(p_bank, np.linspace(.1, .9, 9)))
    ldec = np.digitize(lens, np.quantile(lens, np.linspace(.1, .9, 9)))

    out = {}
    for row in v2["top"][:TOPN]:
        j = row["feat"]
        f = F[:, j]
        hi = np.argsort(-f)[:40]
        hi = [i for i in hi if f[i] > 0][:20]
        # zero-activation pool matched on (bank-decile, length-decile)
        pool = [i for i in np.flatnonzero(f == 0)]
        need = [(qdec[i], ldec[i]) for i in hi]
        used, lo = set(), []
        for cell in need:
            for i in pool:
                if i not in used and (qdec[i], ldec[i]) == cell:
                    used.add(i); lo.append(i); break
        m = min(len(hi), len(lo), 10)
        if m < 6:
            out[str(j)] = {"skip": f"only {m} matched pairs"}
            continue
        seta = "\n---\n".join(texts[i][:1100] for i in hi[:m])
        setb = "\n---\n".join(texts[i][:1100] for i in lo[:m])
        try:
            resp = glm(PROMPT.format(seta=seta, setb=setb))
            s = resp[resp.index("{"):resp.rindex("}") + 1]
            parsed = json.loads(s)
        except Exception as e:
            parsed = {"error": str(e)[:200], "raw": resp[:400] if 'resp' in dir() else ""}
        parsed["partial_rho"] = row["partial_rho"]
        parsed["n_pairs"] = m
        out[str(j)] = parsed
        print(f"feat {j} (rho {row['partial_rho']:+.3f}): "
              f"{parsed.get('name', parsed.get('error', '?'))}", flush=True)
    json.dump(out, open(HERE / "sae_verbalizations_cw.json", "w"), indent=1)
    print("VERBALIZE_DONE", flush=True)


if __name__ == "__main__":
    main()
