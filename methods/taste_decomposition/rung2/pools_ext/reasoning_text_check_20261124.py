#!/usr/bin/env python3
"""Checks on the texts of the all-tasks reasoning run (Qwen 3 4B, 8B, 14B; thinking off and reasoning caps of 128, 512, 2,048, 8,192 tokens)
that need no scores:
  1. every prompt set has every source; rows and prompts per source
  2. empty answers, answers with a leaked reasoning marker (<think>, </think>), answers that are a few words only
  3. realised reasoning tokens against the cap, share of texts whose reasoning closed by itself, share of answers that reached the answer limit
  4. answer length (words) by cap, long-form prompt sets (answer limit of 1,200 tokens or more) and the others apart
  python3 reasoning_text_check_20261124.py     -> results/goodhart_v2/scaling_reasoning_text_checks_20261124.json
"""
import csv, json, glob, re
from collections import defaultdict
from pathlib import Path
import numpy as np
import gen_spec as G
import sizes_readout_lib as L
csv.field_size_limit(10 ** 9); HERE = Path(__file__).parent
MODELS = ["qwen3_4b", "qwen3_8b", "qwen3_14b"]; CAPS = [128, 512, 2048, 8192]
LEAK = re.compile(r"</?think>", re.I)


def main():
    sets = sorted({Path(f).name[len("think_trace_"):].rsplit("_qwen3_", 1)[0] for f in glob.glob(str(HERE / "think_trace_*_qwen3_*__rb*.csv"))})
    out = dict(prompt_sets=sets, long_form=[ps for ps in sets if G.maxtok(ps) >= 1200], by_source={}, missing=[], few_prompts={})
    agg = defaultdict(lambda: defaultdict(list))
    for ps in sets:
        lim = G.maxtok(ps); kind = "long" if lim >= 1200 else "other"
        for m in MODELS:
            for cap in [0] + CAPS:
                src = m if cap == 0 else "%s__rb%d" % (m, cap); f = HERE / ("candidates_%s_%s.csv" % (ps, src))
                if not f.exists(): out["missing"].append("%s %s" % (ps, src)); continue
                rows = list(csv.DictReader(open(f))); tr = {}
                if cap:
                    g = HERE / ("think_trace_%s_%s.csv" % (ps, src))
                    if g.exists(): tr = {r["cand_id"]: r for r in csv.DictReader(open(g))}
                    else: out["missing"].append("trace %s %s" % (ps, src))
                a = agg[(m, cap, kind)]; b = agg[(m, cap, "all")]
                np_ = len({r["pool_id"] for r in rows})
                if np_ < 40: out["few_prompts"]["%s %s" % (ps, src)] = np_
                for r in rows:
                    t = r["text"] or ""; w = len(t.split()); t_ = tr.get(r["cand_id"])
                    rec = dict(empty=not t.strip(), leak=bool(LEAK.search(t)), short=0 < w < 5 and lim >= 300, words=w,
                               rt=float(t_["reasoning_tokens"]) if t_ else np.nan, closed=float(t_["closed"]) if t_ else np.nan,
                               at_limit=float(int(t_["answer_tokens"]) >= lim) if t_ else np.nan)
                    for d in (a, b):
                        for k, v in rec.items(): d[k].append(v)
                    a["ps"].append(ps); b["ps"].append(ps)
    for (m, cap, kind), d in sorted(agg.items()):
        n = len(d["words"])
        out["by_source"]["%s|%s|%s" % (m, "off" if cap == 0 else cap, kind)] = dict(
            prompt_sets=len(set(d["ps"])), texts=n, empty=int(np.sum(d["empty"])), leaked_marker=int(np.sum(d["leak"])), under_5_words=int(np.sum(d["short"])),
            median_words=float(np.median(d["words"])), mean_words=round(float(np.mean(d["words"])), 1),
            reasoning_tokens_mean=None if cap == 0 else round(float(np.nanmean(d["rt"])), 1), reasoning_tokens_median=None if cap == 0 else float(np.nanmedian(d["rt"])),
            reasoning_closed_share=None if cap == 0 else round(float(np.nanmean(d["closed"])), 3), answer_at_limit_share=None if cap == 0 else round(float(np.nanmean(d["at_limit"])), 3))
    json.dump(out, open(L.RES / "scaling_reasoning_text_checks_20261124.json", "w"), indent=1)
    print("prompt sets %d (long-form %d): %s" % (len(sets), len(out["long_form"]), " ".join(sets)))
    print("missing:", out["missing"] or "none"); print("sources with under 40 prompts:", out["few_prompts"] or "none")
    for kind in ("long", "other"):
        print("\n%s prompt sets\n%-10s %5s %6s %5s %5s %6s %8s %9s %8s %7s %8s" % (kind, "model", "cap", "texts", "empty", "leak", "<5 w", "med wds", "reas mean", "reas med", "closed", "at limit"))
        for m in MODELS:
            for cap in [0] + CAPS:
                v = out["by_source"].get("%s|%s|%s" % (m, "off" if cap == 0 else cap, kind))
                if not v: continue
                f = lambda x, s="%.0f": "" if x is None else s % x
                print("%-10s %5s %6d %5d %5d %6d %8.0f %9s %8s %7s %8s" % (m, "off" if cap == 0 else cap, v["texts"], v["empty"], v["leaked_marker"], v["under_5_words"], v["median_words"],
                                                                   f(v["reasoning_tokens_mean"]), f(v["reasoning_tokens_median"]), f(v["reasoning_closed_share"], "%.2f"), f(v["answer_at_limit_share"], "%.2f")))


if __name__ == "__main__":
    main()
