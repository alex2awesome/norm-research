#!/usr/bin/env python3
"""Verify the historical joint prompt against cache hashes and saved score bytes."""
import ast
from collections import Counter, defaultdict
import gzip
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
STATE=ROOT/"outputs/residual_battery/scaling"


def ordered_indices(rubrics,names):
    choices=[[i for i,m in enumerate(rubrics) if m.get("name")==str(name)] for name in names]
    candidates=[seq for seq in itertools.product(*choices) if all(a<b for a,b in zip(seq,seq[1:]))]
    if len(candidates)!=1:raise ValueError(f"Stored names and sorted medoid indices permit {len(candidates)} orders")
    return list(candidates[0])


def parse_response(response,k):
    levels=np.full(k,np.nan);applicable=np.zeros(k,bool)
    if not response:return levels,applicable
    lo,hi=response.find("["),response.rfind("]")
    try:values=json.loads(response[lo:hi+1]) if 0<=lo<hi else []
    except (ValueError,TypeError):values=[]
    for obj in values:
        if not isinstance(obj,dict):continue
        j=obj.get("index")
        if isinstance(j,int) and 0<=j<k and obj.get("applicable",True) and obj.get("score") is not None:
            levels[j]=float(np.clip(obj["score"],0.,1.));applicable[j]=True
    return levels,applicable


def run():
    source=STATE/"frozen_sources/gepa_viable.py"
    tree=ast.parse(source.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="_judge_prompt")
    namespace={};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),"exec"),namespace)
    prompt_fn=namespace["_judge_prompt"]
    bank_path=ROOT/"datasets/press-releases/pr_A_k3_scores.npz"
    z=np.load(bank_path,allow_pickle=True)
    rubrics_path=ROOT/"datasets/press-releases/rubrics.jsonl"
    rubrics=[json.loads(l) for l in rubrics_path.read_text().splitlines() if l.strip()]
    indices=ordered_indices(rubrics,z["names"]);selected=[rubrics[i] for i in indices]
    specs=[SimpleNamespace(name=m["name"],rubric_text=m.get("description",""),description=m.get("description","")) for m in selected]
    population=pd.read_parquet(ROOT/"datasets/press-releases/press_release_deconfounded.parquet")
    docs=dict(zip(population.id.astype(str),population.text.fillna("")))
    cache_path=ROOT/"outputs/pr_A_k3/judge_cache/judge.jsonl"
    cache_records=list(map(json.loads,cache_path.read_text().splitlines()))
    cached={r["key"]:r["response"] for r in cache_records}
    available=defaultdict(list)
    for i,r in enumerate(cache_records):available[r["key"]].append((i,*parse_response(r["response"],len(specs))))
    e=np.load(ROOT/"methods/taste_decomposition/fusion/t0_rows/press_verdict.npz",allow_pickle=True)
    E=set(e["ids"].astype(str));matches=[];missing=[];mismatches=[];last_value_mismatches=[];keys=[]
    assert len(cache_records)==len(z["ids"]),"Expected one cached response per bank row"
    for i,rid in enumerate(z["ids"].astype(str)):
        prompt=prompt_fn(specs,docs[rid],3600);key=hashlib.sha256(prompt.encode()).hexdigest()[:16];keys.append(key)
        if key not in cached:missing.append(rid);continue
        matches.append(rid)
        # Identical texts were generated separately in concurrent batches. The
        # cache is append-only but not in bank-row order. Verify a one-to-one
        # matching of stored rows to cached responses at the identical key.
        candidates=available[key]
        match=next((j for j,(_,levels,app) in enumerate(candidates)
                    if np.array_equal(levels,z["levels"][i],equal_nan=True)
                    and np.array_equal(app,z["applicable"][i])),None)
        if match is None:mismatches.append(rid)
        else:candidates.pop(match)
        last_levels,last_app=parse_response(cached[key],len(specs))
        if not np.array_equal(last_levels,z["levels"][i],equal_nan=True) or not np.array_equal(last_app,z["applicable"][i]):last_value_mismatches.append(rid)
    header=prompt_fn([],"",3600).split("\n\nCRITERIA:\n")[0]
    canonical_path=ROOT/"methods/taste_decomposition/results/press_verdict_pr_A_k3_scores_CACHE.npz"
    canonical=np.load(canonical_path,allow_pickle=True)
    assert np.array_equal(z["ids"].astype(str),canonical["ids"].astype(str))
    for name in ("levels","applicable"):
        assert np.array_equal(z[name],canonical[name],equal_nan=True),name
    audit=dict(historical_prompt_recovered=not missing,stored_scores_exactly_recovered=not mismatches,n_bank=len(z["ids"]),n_E=len(E),
               cache_entries=len(cached),unique_reconstructed_keys=len(set(keys)),matched_bank_rows=len(matches),
               matched_E_rows=len(E.intersection(matches)),missing_ids=missing,parsed_score_mismatch_ids=mismatches,
               cache_records=len(cache_records),duplicate_prompt_keys=sum(n>1 for n in Counter(keys).values()),
               cache_response_multiset_verified=not mismatches and not any(available.values()),canonical_bank_equal=True,
               last_value_dictionary_mismatch_ids=last_value_mismatches,
               cache_sha256=hashlib.sha256(cache_path.read_bytes()).hexdigest(),
               cache_duplicate_explanation="Every bank row matches a distinct cached response at its exact prompt hash. Cache append order differs from bank order. Collapsing duplicate prompt keys to their last response changes ten rows.",
               first_item=dict(id=str(z["ids"][0]),key=keys[0],matches=keys[0] in cached),
               source="gepa_viable.py::_judge_prompt (June 30 fork)",source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
               rubric_indices=indices,criteria_order="Original sorted medoid indices, disambiguated by stored name sequence",
               truncation_chars=3600,descriptions_truncated=False,
               model="nvidia/Llama-3.3-70B-Instruct-FP8",revision="fde04ee76a27704c88f569542ef023b57d4d0362",kv_cache_dtype="fp8",vllm_version="0.17.0")
    assert not missing and not mismatches,audit
    assert E.issubset(matches)
    audit["stored_bank_sha256"]=hashlib.sha256(bank_path.read_bytes()).hexdigest()
    audit["canonical_bank_sha256"]=hashlib.sha256(canonical_path.read_bytes()).hexdigest()
    (STATE/"press_provenance_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    freeze=dict(header=header,criteria=selected,rubric_indices=indices,max_chars=3600,max_tokens=1500,temperature=0.,
                model=audit["model"],revision=audit["revision"],kv_cache_dtype="fp8",vllm_version="0.17.0",
                proof=audit)
    (STATE/"inputs").mkdir(exist_ok=True)
    (STATE/"inputs/press_historical_prompt.json").write_text(json.dumps(freeze,indent=2)+"\n")
    with gzip.open(STATE/"inputs/press_historical_texts.jsonl.gz","wt") as fh:
        for rid in e["ids"].astype(str):fh.write(json.dumps(dict(id=rid,text=docs[rid][:3600]))+"\n")
    print(json.dumps(audit,indent=2),flush=True)


if __name__=="__main__":run()
