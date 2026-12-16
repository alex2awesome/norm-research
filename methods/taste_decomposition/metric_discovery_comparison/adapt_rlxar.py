#!/usr/bin/env python3
"""RL-XAR-style rubric meta-optimization (Weston, Kulikov, Saha, "Towards RL for Superhuman Text: Unslopping AI",
Meta FAIR blog, 2026-09-28) as a metric-discovery baseline for the head-to-head (2026-09-29).

The method has four layers:
  1. a META-PROMPT: instructions to a rubric-writer model on how to write a scoring rubric for the task;
  2. a RUBRIC: the criteria the rubric-writer produces from the meta-prompt;
  3. a JUDGE: a model that scores each text against the rubric (0-10 per criterion, mean = rubric score);
  4. a META-OPTIMIZER: a model that is shown the current meta-prompt, the score GAP the rubric achieves on a small
     training set, and the failure cases, and proposes a revised meta-prompt that "widens the gap for genuine-quality
     reasons, not superficial tells"; the best meta-prompt by held-out gap is kept.  Iterate.
In the original the gap is expert-human text minus model text (then RL trains the writer on the rubric).  Here the
gap is the community's positive outcome minus the negative one (upvoted vs not, accepted vs rejected), which is the
same quantity every other discovery arm optimizes, and the RL stage is not used: the final rubric's criteria are
emitted as a criteria bank under the shared contract (name / description / source) and scored by the judge of record.

Matched-arm settings: rubric writer, judge and meta-optimizer are all the shared Qwen3-32B server; thinking ON for
rubric writing and meta-optimization, OFF for judging (as for the other arms).  Sees ONLY exported training rows.

  MD_BASE_URL=http://127.0.0.1:8391/v1 MD_MODEL=qwen3-32b python adapt_rlxar.py jokes_community
"""
from __future__ import annotations
import argparse, json, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SYSTEM = "rlxar"
sys.path.insert(0, str(HERE))
from score_banks import ITEM  # task -> (role, item noun, article); the judge-of-record's own vocabulary  # noqa: E402


def load_rows(task):
    rows = [json.loads(l) for l in open(OUT / "inputs" / f"{task}.jsonl", encoding="utf-8")]
    meta = json.load(open(OUT / "inputs" / f"{task}.meta.json"))
    return rows, meta


def strip_think(t):
    return re.sub(r"<think>.*?</think>", "", t or "", flags=re.S).strip()


class LLM:
    def __init__(self, base_url, model, timeout=900):
        from openai import OpenAI
        self.c = OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout)
        self.model = model; self.calls = 0; self.ptok = 0; self.ctok = 0; self.errors = 0

    def __call__(self, prompt, max_tokens=1500, temperature=0.7, think=True):
        try:
            r = self.c.chat.completions.create(model=self.model, max_tokens=max_tokens, temperature=temperature,
                                               messages=[{"role": "user", "content": prompt}],
                                               extra_body={"chat_template_kwargs": {"enable_thinking": bool(think)}})
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            return f"__ERROR__ {type(e).__name__}: {str(e)[:150]}"
        self.calls += 1; self.ptok += r.usage.prompt_tokens; self.ctok += r.usage.completion_tokens
        return strip_think(r.choices[0].message.content)


def initial_meta_prompt(role, item, art, k):
    return (f"You are writing a scoring rubric that an expert {role} would use to judge {art} {item}. "
            f"Write exactly {k} criteria. Each criterion needs a short name (at most six words), one sentence that a careful "
            f"reader could check on a new {item} from its text alone, and what a score of 0 and a score of 10 look like. "
            f"The rubric should reward the genuine quality of the {item}, not surface features such as its length, "
            f"formatting or topic. Answer with exactly {k} lines, each formatted:\n"
            f"<name> | <one checkable sentence> | 0 = <what fails looks like>; 10 = <what excellent looks like>")


def parse_rubric(txt, k):
    out = []
    for line in (txt or "").splitlines():
        line = re.sub(r"^\s*[-*\d.)]+\s*", "", line.strip())
        if line.count("|") < 1:
            continue
        parts = [p.strip().strip("*").strip() for p in line.split("|")]
        name, desc = parts[0], parts[1]
        anchors = parts[2] if len(parts) > 2 else ""
        if 2 <= len(name) <= 120 and len(desc) > 15:
            out.append({"name": name[:120], "description": desc[:400], "anchors": anchors[:300]})
        if len(out) >= k:
            break
    return out


def rubric_text(rub):
    return "\n".join(f"{i+1}. {c['name']}: {c['description']}" + (f" ({c['anchors']})" if c.get("anchors") else "")
                     for i, c in enumerate(rub))


def judge_prompt(rub, item, text, chars):
    return (f"Score the following {item} against every criterion of the rubric. For each criterion give an integer from 0 to 10.\n\n"
            f"RUBRIC:\n{rubric_text(rub)}\n\n{item.upper()}:\n{text[:chars]}\n\n"
            f"Answer with exactly {len(rub)} lines, '<criterion number>: <score>', and nothing else.")


def parse_scores(txt, k):
    s = [np.nan] * k
    for line in (txt or "").splitlines():
        m = re.match(r"\s*(\d+)\s*[:.)-]\s*(\d+(?:\.\d+)?)", line)
        if m:
            i, v = int(m.group(1)) - 1, float(m.group(2))
            if 0 <= i < k and 0 <= v <= 10:
                s[i] = v
    return s


def judge_set(llm, rub, item, rows, chars, workers):
    prompts = [judge_prompt(rub, item, r["text"], chars) for r in rows]
    with ThreadPoolExecutor(workers) as ex:
        outs = list(ex.map(lambda p: llm(p, max_tokens=120, temperature=0.0, think=False), prompts))
    S = np.array([parse_scores(o, len(rub)) for o in outs], float)  # rows x criteria
    return S


def gap_stats(S, y):
    score = np.nanmean(S, axis=1)
    ok = ~np.isnan(score)
    if ok.sum() < 4 or len(set(y[ok])) < 2:
        return dict(gap=float("nan"), auc=float("nan"), score=score)
    from sklearn.metrics import roc_auc_score
    pos, neg = score[ok & (y == 1)], score[ok & (y == 0)]
    return dict(gap=float(pos.mean() - neg.mean()), auc=float(roc_auc_score(y[ok], score[ok])), score=score)


def failure_cases(S, y, rows, rub, pos_name, neg_name, n_each, chars):
    score = np.nanmean(S, axis=1)
    order = np.argsort(np.where(np.isnan(score), 5.0, score))
    low_pos = [i for i in order if y[i] == 1][:n_each]                # positives the rubric scored low
    high_neg = [i for i in order[::-1] if y[i] == 0][:n_each]         # negatives the rubric scored high
    blocks = []
    for tag, idx in ((pos_name, low_pos), (neg_name, high_neg)):
        for i in idx:
            per = ", ".join(f"{c['name']}={'NA' if np.isnan(S[i, j]) else int(S[i, j])}" for j, c in enumerate(rub))
            blocks.append(f"OUTCOME: {tag} | rubric score {score[i]:.1f}\n{rows[i]['text'][:chars]}\n  per-criterion: {per}")
    return "\n\n".join(blocks)


def optimizer_prompt(meta, item, pos_name, neg_name, stats, hist, fails, max_words):
    hist_txt = "\n".join(f"  iteration {h['it']}: gap {h['gap']:+.2f}, AUC {h['auc']:.3f}, {h['k']} criteria" for h in hist)
    return (f"You are optimizing the META-PROMPT below. The meta-prompt instructs a model to write a scoring rubric for {item}s; "
            f"a judge then scores {item}s with that rubric (0-10 per criterion, averaged).\n\n"
            f"A community gives each {item} one of two outcomes: \"{pos_name}\" or \"{neg_name}\". We want the rubric's score to be "
            f"higher for \"{pos_name}\" {item}s than for \"{neg_name}\" ones.\n\n"
            f"CURRENT META-PROMPT:\n<META>\n{meta}\n</META>\n\n"
            f"RESULT ON THE TRAINING SET: gap (mean score of \"{pos_name}\" minus mean score of \"{neg_name}\") = {stats['gap']:+.2f}; AUC = {stats['auc']:.3f}.\n"
            f"HISTORY:\n{hist_txt}\n\n"
            f"FAILURE CASES (\"{pos_name}\" {item}s the rubric scored low, then \"{neg_name}\" {item}s it scored high):\n{fails}\n\n"
            f"Propose a REVISED meta-prompt that widens the gap for genuine-quality reasons, not superficial tells. The rubric writer "
            f"must not be told the outcome labels, and the revised meta-prompt must not steer toward length, formatting, topic or "
            f"other surface features. Consolidate criteria rather than accumulating requirements; keep the meta-prompt under "
            f"{max_words} words, and keep the same output format instruction (one criterion per line, '<name> | <sentence> | 0 = ...; 10 = ...').\n"
            f"Output only the revised meta-prompt between <META> and </META> tags.")


def extract_meta(txt, fallback):
    m = re.search(r"<META>(.*?)</META>", txt or "", flags=re.S)
    return m.group(1).strip() if m and len(m.group(1).strip()) > 80 else fallback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--base-url", default=os.environ.get("MD_BASE_URL", "http://127.0.0.1:8391/v1"))
    ap.add_argument("--model", default=os.environ.get("MD_MODEL", "qwen3-32b"))
    ap.add_argument("--iters", type=int, default=int(os.environ.get("MD_XAR_ITERS", 6)))
    ap.add_argument("--k", type=int, default=8, help="criteria per rubric")
    ap.add_argument("--n-opt", type=int, default=24, help="training items per class for the gap")
    ap.add_argument("--n-val", type=int, default=16, help="held-out items per class for keep-best")
    ap.add_argument("--n-fail", type=int, default=4)
    ap.add_argument("--chars", type=int, default=1500)
    ap.add_argument("--max-words", type=int, default=350)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20260922)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    rows, meta = load_rows(a.task)
    role, item, art = ITEM.get(a.task, ("expert reader", "text", "a"))
    pos_name, neg_name = meta["class_names"]["1"], meta["class_names"]["0"]
    rng = random.Random(a.seed)
    pos = [r for r in rows if r["y"] == 1]; neg = [r for r in rows if r["y"] == 0]
    rng.shuffle(pos); rng.shuffle(neg)
    opt_rows = pos[: a.n_opt] + neg[: a.n_opt]; val_rows = pos[a.n_opt: a.n_opt + a.n_val] + neg[a.n_opt: a.n_opt + a.n_val]
    y_opt = np.array([r["y"] for r in opt_rows]); y_val = np.array([r["y"] for r in val_rows])
    examples = "\n\n".join(f"[{i+1}] {r['text'][:a.chars]}" for i, r in enumerate(rng.sample(opt_rows, min(6, len(opt_rows)))))
    llm = LLM(a.base_url, a.model)
    outdir = OUT / SYSTEM / (a.task + a.tag); outdir.mkdir(parents=True, exist_ok=True)

    meta_prompt = initial_meta_prompt(role, item, art, a.k)
    hist, trace, best = [], [], None
    for it in range(a.iters):
        gen = llm(f"{meta_prompt}\n\nFor grounding, here are a few unlabelled {item}s of the kind the rubric will be applied to:\n\n{examples}",
                  max_tokens=1800, temperature=0.7, think=True)
        rub = parse_rubric(gen, a.k)
        if len(rub) < 3:
            print(f"[{SYSTEM}] it {it}: rubric parse failed ({len(rub)} criteria); retrying once", flush=True)
            gen = llm(meta_prompt, max_tokens=1800, temperature=0.9, think=True); rub = parse_rubric(gen, a.k)
            if len(rub) < 3:
                trace.append(dict(it=it, meta_prompt=meta_prompt, rubric=[], error="rubric parse failed")); continue
        S_opt = judge_set(llm, rub, item, opt_rows, a.chars, a.concurrency); st = gap_stats(S_opt, y_opt)
        S_val = judge_set(llm, rub, item, val_rows, a.chars, a.concurrency); sv = gap_stats(S_val, y_val)
        rec = dict(it=it, k=len(rub), gap=st["gap"], auc=st["auc"], val_gap=sv["gap"], val_auc=sv["auc"],
                   na_rate=float(np.isnan(S_opt).mean()), meta_words=len(meta_prompt.split()))
        hist.append(rec); trace.append(dict(**rec, meta_prompt=meta_prompt, rubric=rub))
        print(f"[{SYSTEM}] it {it}: k={len(rub)} train gap {st['gap']:+.2f} AUC {st['auc']:.3f} | val gap {sv['gap']:+.2f} AUC {sv['auc']:.3f} | NA {rec['na_rate']:.2f}", flush=True)
        key = (-1e9 if np.isnan(sv["gap"]) else sv["gap"], -1e9 if np.isnan(sv["auc"]) else sv["auc"])
        if best is None or key > best["key"]:
            best = dict(key=key, it=it, rubric=rub, meta_prompt=meta_prompt, train=st, val=sv)
        if it == a.iters - 1:
            break
        fails = failure_cases(S_opt, y_opt, opt_rows, rub, pos_name, neg_name, a.n_fail, min(a.chars, 700))
        rev = llm(optimizer_prompt(meta_prompt, item, pos_name, neg_name, st, hist, fails, a.max_words), max_tokens=2500, temperature=0.7, think=True)
        meta_prompt = extract_meta(rev, meta_prompt)

    if best is None:
        print(f"[{SYSTEM}] no rubric produced", flush=True); sys.exit(2)
    with open(outdir / "criteria.jsonl", "w", encoding="utf-8") as fh:
        for c in best["rubric"]:
            fh.write(json.dumps({"name": c["name"], "description": c["description"], "source": SYSTEM}, ensure_ascii=False) + "\n")
    (outdir / "trace.json").write_text(json.dumps(dict(best_iteration=best["it"], best_meta_prompt=best["meta_prompt"], history=hist, iterations=trace), indent=1, ensure_ascii=False))
    cost = dict(system=SYSTEM, task=a.task, model=a.model,
                implementation=("RL-XAR rubric meta-optimization (Weston, Kulikov & Saha 2026, Meta FAIR blog 'Unslopping AI'), reimplemented from the "
                                "blog's description: meta-prompt -> rubric writer -> 0-10 judge -> meta-optimizer shown gap + failure cases; keep-best by "
                                "held-out gap. Adapted: gap = community positive minus negative outcome instead of expert-human minus model; no RL stage."),
                reasoning="thinking ON for rubric writing and meta-optimization, OFF for judging",
                settings=dict(iters=a.iters, k=a.k, n_opt_per_class=a.n_opt, n_val_per_class=a.n_val, n_fail_per_side=a.n_fail, chars=a.chars,
                              max_meta_words=a.max_words, seed=a.seed, keep_best_on="held-out gap, then AUC"),
                n_train_rows_available=len(rows), n_examples_consumed=len(opt_rows) + len(val_rows), n_criteria=len(best["rubric"]),
                best_iteration=best["it"], best_train_gap=best["train"]["gap"], best_train_auc=best["train"]["auc"], best_val_gap=best["val"]["gap"], best_val_auc=best["val"]["auc"],
                history=hist, llm_calls=llm.calls, llm_errors=llm.errors, prompt_tokens=llm.ptok, completion_tokens=llm.ctok, wall_clock_sec=round(time.time() - t0, 1))
    (outdir / "cost.json").write_text(json.dumps(cost, indent=1))
    print(f"[{SYSTEM}] DONE {a.task}: best it {best['it']} k={len(best['rubric'])} val gap {best['val']['gap']:+.2f} AUC {best['val']['auc']:.3f}; calls {llm.calls} tokens {llm.ptok}+{llm.ctok} {cost['wall_clock_sec']}s", flush=True)


if __name__ == "__main__":
    main()
