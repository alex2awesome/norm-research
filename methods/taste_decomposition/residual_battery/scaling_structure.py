#!/usr/bin/env python3
"""Conditional C2/C3, in separate files from the handoff C/E/F runs.

C2 splits each block's frozen, truncated context at blank lines and combines
adjacent sections into at most eight chunks. Each chunk uses C1's eight draws;
the six fixed statistics are mean/max/min/spread/first/last, criterion-major.
C3 keeps the frozen context and criterion and requests a numeric score and
validated character offsets, with temperature zero. No span text is a feature.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

import scaling_builders as B
import scaling_contract as C
import scaling_readout as D
import readout_battery as P
from scaling_rescore import CheckedScorer

STATS=("mean","max","min","spread","first","last")


def chunks(text):
    parts=[s.strip() for s in re.split(r"\n\s*\n",text) if s.strip()]
    if not parts:
        return [text]
    if len(parts)<=8:
        return parts
    # Deterministic adjacent coalescing keeps every part in its original order.
    return ["\n\n".join(parts[i] for i in ix) for ix in np.array_split(np.arange(len(parts)),8)]


def pool(x):
    """(chunks, criteria) -> (criteria * 6), keeping NA endpoints as NA."""
    out=np.full((x.shape[1],6),np.nan)
    for j in range(x.shape[1]):
        good=x[:,j][np.isfinite(x[:,j])]
        if len(good):
            out[j,:4]=[good.mean(),good.max(),good.min(),good.max()-good.min()]
        out[j,4:]=[x[0,j],x[-1,j]]
    return out.ravel()


def item_chunks(render_context,row,field):
    """Preserve question/task scaffolding around each paragraph of the item."""
    context=render_context(row)
    marker="__RESIDUAL_BATTERY_ITEM_BOUNDARY_91d3f2__"
    assert marker not in context
    probe=dict(row);probe[field]=marker
    # Mined blocks read this explicit item alias; task/prompt fields stay intact.
    if "_closure_text" in probe:probe["_closure_text"]=marker
    rendered=render_context(probe)
    if rendered.count(marker)!=1:
        raise ValueError("Frozen context does not expose exactly one item boundary")
    prefix,suffix=rendered.split(marker)
    if not context.startswith(prefix) or not context.endswith(suffix):
        raise ValueError("Frozen context scaffold changed with item content")
    body=context[len(prefix):len(context)-len(suffix) if suffix else None]
    return [prefix+part+suffix for part in chunks(body)]


def preflight(cell):
    b=B.build(cell);report={}
    for block in b["blocks"]:
        counts=[len(item_chunks(block["ctx"],row,b.get("item_field","story" if "story" in row else "text"))) for row in b["rows"]]
        report[block["tag"]]=dict(n=len(counts),min_chunks=min(counts),max_chunks=max(counts),total_chunks=sum(counts))
    C.atomic_json(C.OUT/"scaling"/f"c2_context_{cell}.json",dict(cell=cell,blocks=report,passed=True))
    print("C2_CONTEXT_PREFLIGHT_DONE",cell,json.dumps(report),flush=True)


def evidence(text,context,scale):
    try:
        m=re.search(r"\{[^{}]*\}",text)
        j=json.loads(m.group() if m else text)
        score=j["score"]
        score=np.nan if score is None or str(score).upper()=="NA" else float(score)
        maximum=1. if scale=="4tok" else 10.
        if np.isfinite(score) and not 0<=score<=maximum:
            return [np.nan]*3
        start,end=j.get("start"),j.get("end")
        if start is None and end is None:
            return [score,np.nan,np.nan]
        if type(start) is not int or type(end) is not int or not 0<=start<end<=len(context):
            return [score,np.nan,np.nan]
        return [score,start/max(1,len(context)),(end-start)/max(1,len(context))]
    except (ValueError,TypeError,KeyError):
        return [np.nan]*3


def fit_expanded(f,A):
    pieces=[f["V"],A]
    if f.get("a_indicators"):
        # Preserve code_v3's declared applicability-feature convention at each
        # expanded column, just as C1 derives flags from its rescored values.
        pieces.append(np.isfinite(A).astype(float))
    matrices={"ledger":np.column_stack(pieces)}
    if f["tier"]==1 and f["nuis"].shape[1]:
        matrices["F2"]=np.column_stack([matrices["ledger"],f["nuis"]])
    arms={}
    for name,x in matrices.items():
        r=P.fit_arm(f["family"],x,f["dense"],f["y"],f["groups"])
        arms[name]=dict(VA_nl=r["VA_nl_mean"],VAT_nl=r["VAT_nl_mean"],
                        gap=r["VAT_nl_mean"]-r["VA_nl_mean"],
                        _c=r["_oof_VA_nl0"],_d=r["_oof_VAT_nl0"])
    return arms


def readout(cell,leg):
    b=B.build(cell);f=C.frame(cell,b);out=C.OUT/cell
    C.reproduction_gate(cell,out,b,f)
    z=np.load(out/f"{leg}.npz",allow_pickle=False)
    assert list(z["ids"])==list(f["ids"])
    record,_=C.load_leg(out,"record",b["blocks"],f["ids"])
    sampled,_=C.load_leg(out,"sampled",b["blocks"],f["ids"])
    rec=D.fit(f,record);smp=D.fit(f,sampled);structured=fit_expanded(f,z["X"])
    result=dict(cell=cell,leg=leg,n_E=len(f["y"]),n_features=z["X"].shape[1],
                arms=D.public(structured),vs_record=D.contrast(f,rec,structured,2000),
                vs_C1=D.contrast(f,smp,structured,2000),complete=True,
                protocol=json.loads(str(z["protocol_json"].item())))
    if leg=="C2":
        # Freeze the meaning of "C2 moves" before any C2 result is available.
        result["C3_eligible"]=bool(result["vs_C1"]["ledger"]["delta_record_minus_improved"]>.01)
        result["C3_trigger"]="C2 closes >.01 additional ledger AUC gap beyond C1"
    C.atomic_json(D.RESULTS/f"{leg.lower()}_{cell}.json",result)
    print("STRUCTURE_READOUT_DONE",cell,leg,flush=True)


def score(a):
    b=B.build(a.cell);f=C.frame(a.cell,b);out=C.OUT/a.cell
    C.reproduction_gate(a.cell,out,b,f)
    with (D.RESULTS/f"readout_{a.cell}.json").open() as fh:
        base=json.load(fh)
    eligible=base.get("C2_eligible",bool(a.cell in D.LONG_CELLS and base.get("C1",{}).get("ledger",{}).get("delta_record_minus_sampled",0)>.01))
    if a.leg=="C3":
        eligible=json.loads((D.RESULTS/f"c2_{a.cell}.json").read_text()).get("C3_eligible",False)
    if not eligible:
        raise ValueError(f"{a.cell}/{a.leg}: conditional trigger was not met")
    from vllm import LLM,SamplingParams
    llm=LLM(model=B.R.GEMMA4,dtype="bfloat16",gpu_memory_utilization=a.gpu_mem,
            max_model_len=b["max_model_len"],enable_prefix_caching=True,
            trust_remote_code=True,max_num_seqs=48,max_num_batched_tokens=8192,
            limit_mm_per_prompt={"image":0,"audio":0})
    sc=CheckedScorer(out,llm,a);sc.gate_checked=True
    matrices=[];names=[];chunk_counts={}
    for block in b["blocks"]:
        k=len(block["crits"]);prompts=[];counts=[];contexts=[]
        for row in b["rows"]:
            context=block["ctx"](row)
            field=b.get("item_field","story" if "story" in row else "text")
            parts=item_chunks(block["ctx"],row,field) if a.leg=="C2" else [context]
            counts.append(len(parts))
            for part in parts:
                for criterion in block["crits"]:
                    prompt=B.R.render(block["sys"],part,criterion["text"])
                    if a.leg=="C3":
                        prompt += ('\nFor this evidence-span readout, return ONLY a JSON object with keys '
                                   '"score", "start", "end". Use the criterion score scale above; '
                                   'use null for NA. Start (inclusive) and end (exclusive) are zero-based '
                                   'CHARACTER offsets into the supplied item context, starting at its first '
                                   'character, identifying the shortest supporting span. If no span supports '
                                   'the score, use null for both offsets. Do not include explanation or quotes.')
                    prompts.append(prompt);contexts.append(part)
        if a.leg=="C2":
            values=np.nanmean(sc.sampled(f"C2__{block['tag']}",prompts,block["parse"]),axis=1)
            position=0;matrix=[]
            for count in counts:
                matrix.append(pool(values[position:position+count*k].reshape(count,k)))
                position+=count*k
            chunk_counts[block["tag"]]=counts
            suffixes=STATS
        else:
            # Parser depends on context; score cached raw generations to three
            # numeric features with a per-batch positional extractor.
            position=[0]
            def extract(result):
                ix=position[0];position[0]+=1
                return evidence(result.outputs[0].text,contexts[ix],block["scale"])
            # Resume separately for each chunk so parser indices stay aligned.
            values=[]
            sp=SamplingParams(temperature=0.,max_tokens=96)
            for start,pp in B.R.chunked(prompts,a.chunk):
                position[0]=start
                values.append(sc._run(f"C3__{block['tag']}__batch{start}",pp,sp,extract,3))
            matrix=np.concatenate(values).reshape(len(f["ids"]),k*3)
            suffixes=("score","relative_span_start","relative_span_length")
        matrices.append(np.asarray(matrix));names.extend(f"{block['tag']}::{c['id']}::{s}" for c in block["crits"] for s in suffixes)
    protocol=dict(leg=a.leg,judge=B.R.GEMMA4,temperature=1. if a.leg=="C2" else 0.,
                  n_samples=8 if a.leg=="C2" else 1,chunk_counts=chunk_counts,
                  context="each block's unchanged frozen truncation view",features=names,
                  C3_trigger="C2 closes >.01 additional ledger AUC gap beyond C1")
    np.savez_compressed(out/f"{a.leg}.npz",ids=f["ids"].astype(str),X=np.column_stack(matrices),protocol_json=json.dumps(protocol))
    print("STRUCTURE_SCORE_DONE",a.cell,a.leg,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cell",required=True);p.add_argument("--leg",choices=("C2","C3"),required=True)
    p.add_argument("--readout",action="store_true");p.add_argument("--gpu-mem",type=float,default=.48)
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--chunk",type=int,default=12000);a=p.parse_args()
    preflight(a.cell) if a.preflight else readout(a.cell,a.leg) if a.readout else score(a)
