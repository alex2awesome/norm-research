"""HypoGeniC adapter (Zhou et al., NLP4Science@EMNLP 2024) for the metric-discovery head-to-head.

Plan of record §5.1.  Algorithm 1 of the paper, with the published hyperparameters:
  num_init 10 initial hypotheses, bank capped at 20, top-k = 5 used for prediction,
  reward  r_i = acc_i + alpha * sqrt(log t / |S_i|)  with alpha = 0.5,
  wrong-example pool flushed into a generation call when it reaches w_max = 10.

Two recorded deviations from the authors' repository, both for cost and both logged in
cost.json:
  (1) the top-k hypotheses are asked for their k predictions in ONE call per example rather
      than k calls, which is what makes a 27-task grid affordable;
  (2) the number of training examples the loop consumes is capped (--max-examples, default
      300 of the 2,000 exported rows); the cap is recorded so a later pass can raise it.
The adapter never scores items and never sees the E rows.  A paper-faithful arm that runs the
authors' own package on four tasks is a separate arm (plan §4.4).
"""
from __future__ import annotations
import argparse, json, math, os, random, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SYSTEM = "hypogenic"

GEN_PROMPT = """You are studying how one community decides which texts it rewards.

The outcome for each text is either "{pos_name}" or "{neg_name}".

Here are labelled examples:
{examples}

Propose {n} DIFFERENT hypotheses about what makes a text get the outcome "{pos_name}".
Each hypothesis must be a property of the text itself that a careful reader could check on a new text.
Do not restate the outcome, and do not mention the labels.
Answer with exactly {n} lines, each formatted:
<short name, at most six words> | <one checkable sentence>"""

REGEN_PROMPT = """You are studying how one community decides which texts it rewards.
The outcome is either "{pos_name}" or "{neg_name}".

Your current hypotheses got these examples WRONG:
{examples}

Your current hypotheses are:
{current}

Propose {n} NEW hypotheses that would explain the examples above, different from the current ones.
Each must be a property of the text itself that a careful reader could check on a new text.
Answer with exactly {n} lines, each formatted:
<short name, at most six words> | <one checkable sentence>"""

PRED_PROMPT = """A community labels each text either "{pos_name}" or "{neg_name}".

TEXT:
{text}

For each numbered hypothesis below, say what outcome it predicts for this text.
{hyps}

Answer with one line per hypothesis, nothing else:
<number>: {pos_name}
or
<number>: {neg_name}"""


def load_rows(task):
    rows = [json.loads(l) for l in open(OUT / "inputs" / f"{task}.jsonl", encoding="utf-8")]
    meta = json.load(open(OUT / "inputs" / f"{task}.meta.json"))
    return rows, meta


def strip_think(t):
    return re.sub(r"<think>.*?</think>", "", t or "", flags=re.S).strip()


class LLM:
    def __init__(self, base_url, model, timeout=600):
        from openai import OpenAI
        self.c = OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout)
        self.model = model
        self.calls = 0
        self.ptok = 0
        self.ctok = 0
        self.errors = 0

    def __call__(self, prompt, max_tokens=700, temperature=0.7, think=True):
        # Reasoning is ON for the generative steps (the plan's matched-arm setting) and OFF for
        # the mechanical prediction step, where a think block would eat the whole budget.
        try:
            r = self.c.chat.completions.create(model=self.model, max_tokens=max_tokens,
                                               temperature=temperature,
                                               messages=[{"role": "user", "content": prompt}],
                                               extra_body={"chat_template_kwargs": {"enable_thinking": bool(think)}})
        except Exception as e:
            self.errors += 1
            return f"__ERROR__ {type(e).__name__}: {str(e)[:150]}"
        self.calls += 1
        self.ptok += r.usage.prompt_tokens
        self.ctok += r.usage.completion_tokens
        return strip_think(r.choices[0].message.content)


def parse_hyps(txt, n):
    out = []
    for line in (txt or "").splitlines():
        line = line.strip()
        if "|" not in line:
            continue
        line = re.sub(r"^\s*[-*\d.)]+\s*", "", line)
        name, desc = line.split("|", 1)
        name, desc = name.strip().strip("*").strip(), desc.strip()
        if 2 <= len(name) <= 120 and len(desc) > 15:
            out.append({"name": name[:120], "description": desc[:400]})
        if len(out) >= n:
            break
    return out


def fmt_examples(rows, pos_name, neg_name, chars=700):
    return "\n\n".join(f"[{i+1}] OUTCOME: {pos_name if r['y']==1 else neg_name}\n{r['text'][:chars]}"
                       for i, r in enumerate(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--base-url", default=os.environ.get("MD_BASE_URL", "http://127.0.0.1:8391/v1"))
    ap.add_argument("--model", default=os.environ.get("MD_MODEL", "qwen3-32b"))
    ap.add_argument("--num-init", type=int, default=10)
    ap.add_argument("--bank", type=int, default=20)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--wmax", type=int, default=10)
    ap.add_argument("--max-examples", type=int, default=int(os.environ.get("MD_HG_MAX", 300)))
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20260922)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    t0 = time.time()
    rows, meta = load_rows(a.task)
    pos_name = meta["class_names"]["1"]
    neg_name = meta["class_names"]["0"]
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    outdir = OUT / (SYSTEM + a.tag) / a.task
    outdir.mkdir(parents=True, exist_ok=True)
    llm = LLM(a.base_url, a.model)

    # ---- initialisation: num_init hypotheses from a balanced seed batch
    pos = [r for r in rows if r["y"] == 1][:5]
    neg = [r for r in rows if r["y"] == 0][:5]
    seed_rows = pos + neg
    rng.shuffle(seed_rows)
    txt = llm(GEN_PROMPT.format(pos_name=pos_name, neg_name=neg_name, n=a.num_init,
                                examples=fmt_examples(seed_rows, pos_name, neg_name)), max_tokens=2500)
    bank = [{**h, "correct": 0, "seen": 0} for h in parse_hyps(txt, a.num_init)]
    print(f"init: {len(bank)} hypotheses", flush=True)
    if not bank:
        json.dump({"system": SYSTEM, "task": a.task, "status": "INIT_FAILED", "raw": txt[:500]},
                  open(outdir / "cost.json", "w"), indent=1)
        return

    used = {id(r) for r in seed_rows}
    pool = [r for r in rows if id(r) not in used][: a.max_examples]
    wrong, t = [], 1
    BATCH = 20

    def reward(h):
        acc = h["correct"] / h["seen"] if h["seen"] else 0.5
        return acc + a.alpha * math.sqrt(math.log(max(t, 2)) / max(h["seen"], 1))

    def predict(row, top):
        hyps = "\n".join(f"{i+1}. {h['description']}" for i, h in enumerate(top))
        out = llm(PRED_PROMPT.format(pos_name=pos_name, neg_name=neg_name,
                                     text=row["text"][:2500], hyps=hyps),
                  max_tokens=200, temperature=0.0, think=False)
        preds = {}
        for line in out.splitlines():
            m = re.match(r"\s*(\d+)\s*[:.)]\s*(.+)", line)
            if not m:
                continue
            i = int(m.group(1)) - 1
            ans = m.group(2).strip().lower()
            if 0 <= i < len(top):
                preds[i] = 1 if pos_name.lower()[:12] in ans else (0 if neg_name.lower()[:12] in ans else None)
        return preds

    for s in range(0, len(pool), BATCH):
        batch = pool[s:s + BATCH]
        top = sorted(bank, key=reward, reverse=True)[: a.topk]
        with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
            results = list(ex.map(lambda r: (r, predict(r, top)), batch))
        for row, preds in results:
            t += 1
            any_wrong = False
            for i, p in preds.items():
                if p is None:
                    continue
                top[i]["seen"] += 1
                if p == row["y"]:
                    top[i]["correct"] += 1
                else:
                    any_wrong = True
            if any_wrong:
                wrong.append(row)
        if len(wrong) >= a.wmax:
            cur = "\n".join(f"- {h['name']}: {h['description']}" for h in sorted(bank, key=reward, reverse=True)[:8])
            txt = llm(REGEN_PROMPT.format(pos_name=pos_name, neg_name=neg_name, n=5, current=cur,
                                          examples=fmt_examples(wrong[: a.wmax], pos_name, neg_name, 500)),
                      max_tokens=2000)
            new = parse_hyps(txt, 5)
            bank += [{**h, "correct": 0, "seen": 0} for h in new]
            bank = sorted(bank, key=reward, reverse=True)[: a.bank]
            print(f"  t={t}: +{len(new)} hypotheses, bank={len(bank)}, calls={llm.calls}", flush=True)
            wrong = []

    final = sorted(bank, key=reward, reverse=True)
    with open(outdir / "criteria.jsonl", "w", encoding="utf-8") as fh:
        for h in final:
            fh.write(json.dumps({"name": h["name"], "description": h["description"], "source": SYSTEM}) + "\n")
    json.dump({"system": SYSTEM, "task": a.task, "model": a.model,
               "implementation": "faithful reimplementation of Algorithm 1 (authors' package not used); "
                                 "deviations: one prediction call per example for all top-k hypotheses, "
                                 "and a cap on training examples consumed",
               "reasoning": "thinking ON for generation, OFF for prediction (recorded deviation)",
               "settings": {"num_init": a.num_init, "bank": a.bank, "topk": a.topk, "alpha": a.alpha,
                            "wmax": a.wmax, "max_examples": a.max_examples, "seed": a.seed},
               "n_train_rows_available": len(rows), "n_examples_consumed": t - 1,
               "n_criteria": len(final), "llm_calls": llm.calls, "llm_errors": llm.errors,
               "prompt_tokens": llm.ptok, "completion_tokens": llm.ctok,
               "accuracy_of_final_bank": {h["name"]: (round(h["correct"] / h["seen"], 3) if h["seen"] else None) for h in final},
               "wall_clock_sec": round(time.time() - t0, 1)},
              open(outdir / "cost.json", "w"), indent=1)
    print(f"{SYSTEM} {a.task}: {len(final)} criteria, {llm.calls} calls, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
