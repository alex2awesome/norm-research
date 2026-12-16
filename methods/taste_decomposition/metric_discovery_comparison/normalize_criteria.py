"""Shared criterion normaliser for the metric-discovery head-to-head (plan §5.6).

Every system phrases its output in its own house style, and those styles are not comparable
as judge prompts.  This step rewrites all of them into ONE form -- a single declarative
sentence about a property of the item, scoreable on its own -- so that the scoring pass
measures what each system DISCOVERED and not how it happened to phrase it.

Why this step exists, from the audit of the first 400 criteria (2026-09-22):
  * HypotheSAEs inherits its naming prompt and says "A text is in Group A if ...".  A judge
    scoring one item has no Group A, so that phrasing has to go.
  * HypoGeniC emits interrogative rules, "Does the paper address ...?".
  * NLParam (when it runs) emits "<predicate>; specifically ...; For example ...".
  * String dedup is not enough: citation percentile carried "Theoretical Analysis Focus"
    and "Theoretical Guarantees Focus" as separate criteria.  The union needs a SEMANTIC
    merge, which is what the embedding pass below does.

Outputs
  out/normalized/<system>/<task>/criteria.jsonl   per-system bank, rewritten, NOT merged
                                                  (each system is scored on its own bank)
  out/normalized/_union/<task>/criteria.jsonl     the union across systems, semantically
                                                  merged, each entry recording every system
                                                  that proposed it (for the missing-mass bound)
  out/normalized/<task>.report.json               what changed, and every merge decision

Deliberately NOT normalised: criterion LENGTH.  HypotheSAEs runs a median of 27 words and
HypoGeniC 12; that is a real difference between the systems and belongs in the results.

  python normalize_criteria.py --dry-run          deterministic clean only, no model calls
  python normalize_criteria.py                    full pass (rewrite + merge)
"""
from __future__ import annotations
import argparse, json, os, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SYSTEMS = ("hypothesaes", "hypogenic", "nlparam", "experigen", "ours", "ours_unsteered", "rlxar")  # rlxar added 2026-09-29

REWRITE = """Rewrite this evaluation criterion so that a judge can apply it to ONE text on its own.

CRITERION AS WRITTEN: {desc}

Rules for your rewrite:
- one declarative sentence stating a property the text either has or lacks;
- no reference to groups, clusters, examples, or other texts;
- no question form;
- do not mention the outcome being predicted, and do not say whether the property is good;
- keep the specific content, including any concrete markers the original names;
- at most 45 words.

Answer with the sentence and nothing else."""

# deterministic pre-clean: the house styles we have actually seen
PATTERNS = [
    (re.compile(r"^\s*(a|the)\s+text\s+is\s+in\s+group\s+a\s+if\s+(it\s+)?", re.I), "The text "),
    (re.compile(r"^\s*texts?\s+in\s+group\s+a\s+", re.I), "The text "),
    (re.compile(r"\s*\(?\s*group\s+[ab]\s*\)?", re.I), ""),
    # NOTE: do-support ("Does the paper address ...?") is deliberately NOT rewritten by rule --
    # dropping "does" leaves "The paper address ...". Interrogatives always go to the model.
    (re.compile(r";\s*specifically[,:]?\s*", re.I), ". Specifically, "),
    (re.compile(r";\s*for example[,:]?\s*", re.I), ". For example, "),
    (re.compile(r"\s+"), " "),
]


def preclean(d):
    s = d.strip()
    for pat, rep in PATTERNS:
        s = pat.sub(rep, s)
    s = s.strip()
    if s and s[-1] == "?":
        s = s[:-1] + "."
    if s and not s.endswith("."):
        s += "."
    return s[:1].upper() + s[1:] if s else s


def needs_llm(orig, cleaned):
    """Judged on the ORIGINAL, not on the half-cleaned string: the rules above can hide the
    very marker that signals a rewrite is needed. Default is to rewrite everything, so that
    all systems end in one house style; this predicate only decides what a --rules-only run
    would leave behind."""
    low = orig.lower().strip()
    return (low.startswith(("does ", "do ", "is ", "are ", "did ", "can ", "has ", "a text is in group",
                            "texts in group", "the text is in group"))
            or orig.strip().endswith("?") or "group a" in low or "group b" in low
            or "these texts" in low or "the examples" in low or len(orig.split()) > 60)


def embed_criteria(texts, encoder, device="cpu"):
    import sys
    sys.path.insert(0, str(HERE))
    from adapt_hypothesaes import embed
    return embed(texts, encoder, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="deterministic clean only, no model calls")
    ap.add_argument("--rules-only", action="store_true", help="rewrite only what the rules cannot fix")
    ap.add_argument("--base-url", default=os.environ.get("MD_BASE_URL", "http://127.0.0.1:8391/v1"))
    ap.add_argument("--model", default=os.environ.get("MD_MODEL", "qwen3-32b"))
    ap.add_argument("--encoder", default=os.environ.get("MD_ENCODER", "BAAI/bge-large-en-v1.5"))
    ap.add_argument("--merge-threshold", type=float, default=0.92)
    ap.add_argument("--concurrency", type=int, default=8)
    # 2026-09-22: scope a run to given systems/tasks so late banks (package-faithful
    # HypotheSAEs, ExperiGen, the five late-exported tasks) can be normalised without
    # touching the already-scored first-pass files or their union.
    ap.add_argument("--systems", nargs="*", default=None, help="subset of systems (default: SYSTEMS)")
    ap.add_argument("--tasks", nargs="*", default=None, help="subset of tasks")
    ap.add_argument("--no-union", action="store_true", help="skip the cross-system union")
    a = ap.parse_args()
    systems = tuple(a.systems) if a.systems else SYSTEMS

    tasks = sorted({d.name for s in systems for d in (OUT / s).glob("*/")
                    if (d / "criteria.jsonl").exists() and (d / "criteria.jsonl").stat().st_size})
    if a.tasks:
        tasks = [t for t in tasks if t in set(a.tasks)]
    if not tasks:
        print("no banks yet"); return
    client = None
    if not a.dry_run:
        from openai import OpenAI
        client = OpenAI(base_url=a.base_url, api_key="EMPTY", timeout=600)

    def rewrite(text):
        r = client.chat.completions.create(
            model=a.model, max_tokens=200, temperature=0.0,
            messages=[{"role": "user", "content": REWRITE.format(desc=text)}],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        out = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S).strip()
        out = out.strip('"').strip()
        return out if 10 < len(out) < 400 else text

    grand = {}
    for task in tasks:
        report = {"task": task, "systems": {}, "merges": []}
        per_system = {}
        for sysname in systems:
            f = OUT / sysname / task / "criteria.jsonl"
            if not f.exists() or not f.stat().st_size:
                continue
            cs = [json.loads(l) for l in open(f, encoding="utf-8")]
            cleaned, llm_used = [], 0
            pre = [preclean(c["description"]) for c in cs]
            todo = ([i for i, p in enumerate(pre) if needs_llm(cs[i]["description"], p)]
                    if a.rules_only else list(range(len(cs))))
            if todo and not a.dry_run:
                with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
                    fixed = list(ex.map(lambda i: rewrite(cs[i]["description"]), todo))
                for i, t in zip(todo, fixed):
                    pre[i] = preclean(t)
                llm_used = len(todo)
            for c, p in zip(cs, pre):
                cleaned.append({"name": c["name"], "description": p, "source": c["source"],
                                "orig_description": c["description"]})
            per_system[sysname] = cleaned
            report["systems"][sysname] = {"n": len(cleaned), "llm_rewrites": llm_used,
                                          "llm_rewrites_pending" if a.dry_run else "llm_rewrites_done": len(todo)}
            d = OUT / "normalized" / sysname / task
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "criteria.jsonl", "w", encoding="utf-8") as fh:
                for c in cleaned:
                    fh.write(json.dumps(c) + "\n")

        if not a.no_union:
            # ---- semantic union across systems
            flat = [(s, c) for s, cs in per_system.items() for c in cs]
            if flat and not a.dry_run:
                E = embed_criteria([c["description"] for _, c in flat], a.encoder)
                S = E @ E.T
                kept, assign = [], {}
                for i in range(len(flat)):
                    hit = None
                    for k in kept:
                        if S[i, k] >= a.merge_threshold:
                            hit = k; break
                    if hit is None:
                        kept.append(i); assign[i] = i
                    else:
                        assign[i] = hit
                        report["merges"].append({"kept": flat[hit][1]["description"][:120],
                                                 "merged": flat[i][1]["description"][:120],
                                                 "cos": round(float(S[i, hit]), 3),
                                                 "systems": [flat[hit][0], flat[i][0]]})
                union = []
                for k in kept:
                    srcs = sorted({flat[i][0] for i, t in assign.items() if t == k})
                    best = max((i for i, t in assign.items() if t == k),
                               key=lambda i: len(flat[i][1]["description"]))
                    union.append({"name": flat[best][1]["name"], "description": flat[best][1]["description"],
                                  "source": "union", "proposed_by": srcs})
                d = OUT / "normalized" / "_union" / task
                d.mkdir(parents=True, exist_ok=True)
                with open(d / "criteria.jsonl", "w", encoding="utf-8") as fh:
                    for c in union:
                        fh.write(json.dumps(c) + "\n")
                report["union"] = {"n_in": len(flat), "n_out": len(union), "n_merged": len(flat) - len(union),
                                   "threshold": a.merge_threshold,
                                   "n_proposed_by_more_than_one": sum(1 for c in union if len(c["proposed_by"]) > 1)}
            (OUT / "normalized").mkdir(parents=True, exist_ok=True)
            json.dump(report, open(OUT / "normalized" / f"{task}.report.json", "w"), indent=1)
            grand[task] = report
        u = report.get("union", {})
        print(f"{task:26s} " + " ".join(f"{s}:{v['n']}" for s, v in report["systems"].items())
              + (f"  union {u.get('n_in')}->{u.get('n_out')} (merged {u.get('n_merged')}, "
                 f"{u.get('n_proposed_by_more_than_one')} found by >1 system)" if u else ("  [dry run]" if a.dry_run else "  [no union]")), flush=True)
    json.dump({"tasks": list(grand), "dry_run": a.dry_run, "when": time.strftime("%F %T")},
              open(OUT / "normalized" / "_manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
