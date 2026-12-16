#!/usr/bin/env python3
"""Side study (2026-11-15, not part of the paper): external one-step decision benchmarks scored by our task models.

A benchmark item set is a source "x:bench_<name>" of score_bank_ext.load_items: each option of each benchmark item is
rendered in the item format of one of our tasks (X) and scored by X's articulated model and X's dense model, exactly as a
generated candidate is. The read-out (xbench_readout.py) asks how often each model, and the tacit part of the dense
model, picks the option the benchmark's ground truth favours.

Item lists: datasets/external_benchmarks/_prepared/<file>.jsonl (built by datasets/external_benchmarks/_code/prepare_benchmarks.py;
sources and licences in datasets/external_benchmarks/README.md).

  bench_brainbench  -> peer_verdict   the published neuroscience abstract against the same abstract with its result altered
  bench_proofbench  -> aops_curation  olympiad proofs written by models, graded 0-7 by experts (incl. 16 per problem from one model)
  bench_opc         -> aops_curation  model-written proofs with a human correct / incorrect verdict
  bench_upworthy    -> bbc_mostread   headline variants of one story shown at random; ground truth = click rate
  bench_proofbench_mse, bench_opc_mse -> mathse_bounty   the same two proof sets, scored by the Math.SE bounty models
  bench_codejudge   -> so_accepted    CodeJudgeBench (code generation): a correct and an incorrect solution of one problem by one
                                      model, rendered as a Stack Overflow question (title, tag "python", problem statement) and answer.
                                      so_accepted takes its base block from so_accepted_baseonly: score that task first, same flags.
"""
import json, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("NR_REPO", HERE.parents[3])); PREP = REPO / "datasets/external_benchmarks/_prepared"
SETS = {
    "bench_brainbench": dict(x="peer_verdict", file="brainbench", truth="pair", note="chance .5; reported: language models about .81, neuroscientists .63"),
    "bench_proofbench": dict(x="aops_curation", file="proofbench", truth="grade", note="expert grade 0-7"),
    "bench_opc": dict(x="aops_curation", file="open_proof_corpus", truth="pair", note="reported judging accuracy of frontier models .88-.91"),
    "bench_upworthy": dict(x="bbc_mostread", file="upworthy", truth="rate", note="reported top-1 accuracy: chance .33, fine-tuned models .47-.49"),
    "bench_proofbench_mse": dict(x="mathse_bounty", file="proofbench", truth="grade", note="expert grade 0-7; problem statement in the place of the question title"),
    "bench_opc_mse": dict(x="mathse_bounty", file="open_proof_corpus", truth="pair", note="reported judging accuracy of frontier models .88-.91; problem statement in the place of the question title"),
    "bench_codejudge": dict(x="so_accepted", also=("so_accepted_baseonly",), file="codejudgebench_codegen", truth="pair",
                            note="chance .5; ground truth = the solution passes the hidden tests"),
}
_C = {}


def rows(name):
    if name not in _C:
        _C[name] = [json.loads(l) for l in open(PREP / (SETS[name]["file"] + ".jsonl")) if l.strip()]
    return _C[name]


def items(task, name):
    S = SETS[name]; assert task == S["x"] or task in S.get("also", ()), f"{name} is rendered for {S['x']}, not {task}"
    out = []
    for r in rows(name):
        if task == "peer_verdict":                   # first-wave item: the abstract is the whole scored text
            it = dict(body=r["abstract"], text=r["abstract"], statement="")
        elif task == "aops_curation":                # first-wave item: render() = "Problem: ...\n\nSolution: ..."; the judge reads statement + body
            import score_bank_ext as E
            it = dict(body=r["solution"], text=E.render("aops_curation", dict(prompt=r["problem"]), r["solution"]), statement=r["problem"])
        elif task == "bbc_mostread":
            import t2_news as N
            it = N._bbc_item(None, r["headline"])
        elif task == "mathse_bounty":                # "QUESTION: <title>\n\nANSWER:\n<answer>": the problem statement stands in for the title
            import tasks2 as T2
            it = T2.get("mathse_bounty")["item"](dict(title=" ".join(r["problem"].split())), r["solution"])
        elif task in ("so_accepted", "so_accepted_baseonly"):
            import tasks2 as T2
            it = T2.get("so_accepted")["item"](dict(title=r["title"], tags="python", q_body=r["question"]), r["answer"])
        else:
            raise KeyError(task)
        out.append(dict(id=r["id"], **it))
    return out


def labels(name):
    return {r["id"]: dict(y=r["y"], group=r["group"], **{k: v for k, v in (r.get("meta") or {}).items()}) for r in rows(name)}


if __name__ == "__main__":
    for n, S in SETS.items():
        its = items(S["x"], n); L = labels(n)
        print(f"{n:18s} -> {S['x']:14s} items {len(its):5d}  groups {len({v['group'] for v in L.values()}):5d}  fields {sorted(k for k in its[0] if k != 'id')}")
