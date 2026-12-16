#!/usr/bin/env python3
"""Proposer inputs for one mining round on generated drafts (see README.md).

Per task: within one model's drafts of one prompt (mining folds only), the pair with the largest difference in the full model's score
z_d among pairs whose CURRENT criteria score differs by at most 0.3 (round 1: the articulated score a, fitted on human text; later
rounds: the held-out-style prediction of the criteria model refit with the earlier rounds' new criteria, round<r-1>/pred_<task>.json).
The pairs with the largest z_d difference are dealt to two proposer instances, half from pretrained and half from post-trained models,
one pair per prompt and instance where possible. The proposer sees the prompt, text A (higher z_d), text B, the names of all criteria so
far, and two existing criteria as format examples. It never sees a score.
  python3 mined_on_generated/build_mining_inputs.py <round> [task ...] -> mined_on_generated/round<r>/{jobs_propose.jsonl, pairs_<task>.json}"""
import csv, hashlib, json, os, sys
from pathlib import Path
import numpy as np
MG = Path(__file__).resolve().parent; HERE = MG.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); os.chdir(HERE)
import tasks2 as T2, gen_spec as G, score_bank_ext as SB  # noqa: E402
from sizes_readout_lib import TASKS as POOLSET, load  # noqa: E402
csv.field_size_limit(10 ** 9)
TASKS = {"mathse_bounty": ("Math.SE bounty award", "Which answer would be awarded the bounty?"), "so_votes": ("Stack Overflow answer votes", "Which answer would get more upvotes?"),
         "so_accepted": ("Stack Overflow accepted answer", "Which answer would the asker accept?"), "homepage_curation_storygrouped": ("Homepage placement", "Which headline would the editors place more prominently on the homepage?"),
         "bbc_mostread": ("BBC most-read", "Which headline is more likely to reach the BBC most-read list?"), "patent_outcome": ("Patent granted", "Which first claim is more likely to be granted by the examiner?"),
         "hashtagwars_verdict": ("#HashtagWars staff picks", "Which tweet would the show's staff pick?"), "peer_bestpaper": ("Best-paper award", "Which paper is more likely to win a best-paper award?"),
         "reedsy_contest": ("Reedsy contest shortlist", "Which story is more likely to be shortlisted in the contest?")}
PAIRS = [("llama8bi__doc", "llama8b_base__doc"), ("qwen14b__doc", "qwen14b_base__doc"), ("gemma27b__doc", "gemma27b_pt__doc"), ("olmo32b_inst__doc", "olmo32b_base__doc")]
SOURCES = [s for p in PAIRS for s in p]; STAGE = {**{po: "post" for po, _ in PAIRS}, **{pr: "pre" for _, pr in PAIRS}}
TAGS = tuple(f"ptx{i}" for i in range(1, 27)) + ("ptx7h",)
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)
fold = lambda pool: h(f"mined-on-generated|{pool}") % 5; MINING = {0, 1, 2}
K_PROPOSE = 8; MAX_DA = 0.3


def texts(t, d):
    ps = POOLSET[t]; src = sorted(set(SOURCES) & set(d["fam"]))
    if t in T2.REG:
        T = T2.get(t); pools = {p["pool_id"]: p for p in T["pools"]()}; rows = T["cands"](src); body = lambda p, raw: T["body"](p, raw)
    else:
        pools = {p["pool_id"]: p for p in G.load_pools(t)}; rows = [x for s in src for x in csv.DictReader(open(HERE / f"candidates_{t}_{s}.csv"))]; body = lambda p, raw: G.clean(t, raw)
    tx = {x["cand_id"]: body(pools[x["pool_id"]], x["text"]) for x in rows if x["pool_id"] in pools}; ok = {x["cand_id"]: x.get("valid", "1") == "1" for x in rows}
    gp = {p["pool_id"]: p for p in G.load_pools(ps)}
    return tx, ok, (lambda pid: G.user_msg(ps, gp[pid]))


def main():
    r = int(sys.argv[1]); out = MG / f"round{r}"; out.mkdir(exist_ok=True); jobs = []
    for t in (sys.argv[2:] or list(TASKS)):
        d = load(t, tags=TAGS); tx, ok, prompt_of = texts(t, d); name, question = TASKS[t]
        cur = d["a"].copy()
        if r > 1:
            pr = json.load(open(MG / f"round{r - 1}" / f"pred_{t}.json")); cur = np.array([pr.get(i, np.nan) for i in d["ids"]])
        long_ = max(len(v) for v in tx.values()) > 2500; cap = 5000 if long_ else 4000; n_pairs = 6 if long_ else 10
        cand = []
        for s in SOURCES:
            for p in np.unique(d["pid"][d["fam"] == s]):
                if fold(p) not in MINING: continue
                q = [i for i in np.flatnonzero((d["fam"] == s) & (d["pid"] == p)) if ok.get(d["ids"][i], True) and tx.get(d["ids"][i], "").strip() and np.isfinite(cur[i])]
                best = None
                for i in q:
                    for j in q:
                        dz = d["zd"][i] - d["zd"][j]
                        if dz > 0.8 and abs(cur[i] - cur[j]) <= MAX_DA and tx[d["ids"][i]].strip() != tx[d["ids"][j]].strip() and (best is None or dz > best[0]): best = (float(dz), int(i), int(j))
                if best: cand.append(dict(source=s, stage=STAGE[s], pool=str(p), dz=best[0], A=str(d["ids"][best[1]]), B=str(d["ids"][best[2]]), da=float(cur[best[1]] - cur[best[2]])))
        cand.sort(key=lambda c: -c["dz"]); inst = {"a": [], "b": []}
        for stage in ("pre", "post"):                      # deal the largest differences alternately, half of each instance per stage, one pair per prompt and instance
            k = 0
            for c in [c for c in cand if c["stage"] == stage]:
                for nm in (("a", "b") if k % 2 == 0 else ("b", "a")):
                    if sum(x["stage"] == stage for x in inst[nm]) < n_pairs // 2 and c["pool"] not in {x["pool"] for x in inst[nm]}: inst[nm].append(c); k += 1; break
        sp = SB.spec("so_accepted_baseonly" if t == "so_accepted" else t); existing = [m["name"] for m in sp["base"]] + [m["name"] for m in SB.spec(t)["mined"]]
        for rr in range(1, r): existing += [c["name"] for c in json.load(open(MG / f"round{rr}" / f"criteria_{t}.json"))]
        ex = [m for m in sp["base"] if m.get("description")][:2]; cut = lambda s_: s_ if len(s_) <= cap else s_[:cap].rstrip() + "\n[text continues]"
        json.dump(dict(task=t, round=r, n_candidate_pairs=len(cand), cap_chars=cap, instances=inst), open(out / f"pairs_{t}.json", "w"), indent=1)
        for nm, pairs in inst.items():
            body = "\n\n".join(f"===== PAIR {i + 1} =====\nPROMPT GIVEN TO THE WRITER:\n{cut(prompt_of(c['pool']))}\n\n--- TEXT A (scored higher) ---\n{cut(tx[c['A']])}\n\n--- TEXT B (scored lower) ---\n{cut(tx[c['B']])}" for i, c in enumerate(pairs))
            prompt = (f"You are helping to describe what distinguishes better from worse texts in one domain.\n\nDOMAIN: {name}. The question a reader would ask: {question}\n"
                      "Each text below was written by a language model in response to the prompt shown with it.\n\n"
                      f"A reference model that predicts the human outcome in this domain (trained on many human-written texts and their outcomes) scored every text. Below are {len(pairs)} pairs. "
                      "In each pair the two texts answer the same prompt and score about the same on the EXISTING CRITERIA listed below, but the reference model scores text A clearly higher than text B.\n\n"
                      f"Propose {K_PROPOSE} NEW criteria that describe why the A texts are better than the B texts. Requirements:\n"
                      "- A careful reader must be able to apply each criterion to a single text read on its own, with its prompt, without knowing how the text was produced.\n"
                      "- Each criterion must describe a property that recurs across several pairs, not a detail of one pair.\n"
                      "- Do not restate an existing criterion; a finer or different property is fine.\n"
                      "- No criteria about length alone, about formatting debris, or about a text being cut off.\n"
                      "- Write each description in the same form as the two FORMAT EXAMPLES, with the same kind of scoring anchors.\n\n"
                      "EXISTING CRITERIA (names only):\n" + "\n".join(f"- {n}" for n in existing) + "\n\nFORMAT EXAMPLES:\n" + "\n\n".join(f"NAME: {m['name']}\nDESCRIPTION: {' '.join(str(m['description']).split())}" for m in ex) +
                      f"\n\n{body}\n\nReply with exactly {K_PROPOSE} criteria and nothing else. Give each as two lines, 'NAME: <at most eight words>' and 'DESCRIPTION: <one paragraph in the form of the examples>', and put a line containing only --- between criteria.")
            jobs.append({"id": f"{t}__r{r}{nm}", "input": prompt})
        print("%-32s candidate pairs %4d | instance a %d (pre %d), b %d (pre %d) | mean z_d difference %.2f, mean criteria-score difference %+.2f | existing criteria %d | prompt chars %s" % (
            t, len(cand), len(inst["a"]), sum(x["stage"] == "pre" for x in inst["a"]), len(inst["b"]), sum(x["stage"] == "pre" for x in inst["b"]), np.mean([x["dz"] for v in inst.values() for x in v]),
            np.mean([x["da"] for v in inst.values() for x in v]), len(existing), [len(j["input"]) for j in jobs[-2:]]), flush=True)
    with open(out / "jobs_propose.jsonl", "a" if sys.argv[2:] else "w") as f:
        for j in jobs: f.write(json.dumps(j) + "\n")
    print(len(jobs), "proposer jobs ->", out / "jobs_propose.jsonl")


if __name__ == "__main__":
    main()
