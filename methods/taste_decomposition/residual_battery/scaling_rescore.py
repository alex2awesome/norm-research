#!/usr/bin/env python3
"""Run the frozen pilot legs on new cells, with a mandatory C0 gate and safe resume.

The existing pilot runner and detached chains remain unchanged. This entrypoint adds
the scaling builders, hashes every cached prompt batch, and refuses sampled scoring
until the record and anchor checks pass. Use --dry-run for CPU-only preparation.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

import scaling_builders as B
import scaling_contract as C

R = B.R


def yes_no_mass(output,pos_ids,neg_ids):
    """Frozen T0 readout uses token IDs, never tokenizer display strings."""
    py=pn=0.
    for tid,obj in output.outputs[0].logprobs[0].items():
        value=getattr(obj,"logprob",obj)
        if not math.isfinite(value):continue
        if int(tid) in pos_ids:py+=math.exp(value)
        elif int(tid) in neg_ids:pn+=math.exp(value)
    if py+pn<=0:
        raise ValueError("No finite Yes/No mass in masked holistic scoring")
    return [py/(py+pn),py+pn]


class CheckedScorer(R.Scorer):
    def __init__(self, out, llm, args):
        super().__init__(out, llm, args)
        self.sp_para.temperature = .8  # frozen prereg E2, rather than pilot's .9
        from vllm import SamplingParams
        frozen=B.R._mod(B.FUSION/"t0_score_vllm.py","scale_t0_rules")
        templates=json.loads((B.FUSION/"t0_templates.json").read_text())
        pos,neg,realized=frozen.build_variant_ids(llm.get_tokenizer(),templates["score"]["yes_no_variants"])
        self.pos_ids,self.neg_ids=set(pos),set(neg)
        allowed=sorted(set(pos)|set(neg))
        self.sp_logprob=SamplingParams(temperature=0.,max_tokens=1,logprobs=len(allowed),allowed_token_ids=allowed)
        C.atomic_json(out/"holistic_token_variants.json",realized)

    def _run(self, key, prompts, sp, extract, width):
        # Shape alone cannot establish cache identity after a prompt/builder repair.
        signature = C.fingerprint([str(sp), str(self.args.chunk), *prompts])
        path = self.out / "parts" / f"{key}.sha256.json"
        if path.exists():
            if json.loads(path.read_text())["sha256"] != signature:
                raise ValueError(f"Prompt or sampler changed for cached {key}")
        else:
            if list((self.out / "parts").glob(f"{key}__*.npy")):
                raise ValueError(f"Unverified legacy cache for {key}; use a separate output directory")
            C.atomic_json(path, {"sha256": signature})
        values=[]
        for i, chunk in R.chunked(prompts, self.args.chunk):
            part=self.out/"parts"/f"{key}__{i}.npy"
            if part.exists():
                value=np.load(part)
                if value.shape != (len(chunk),width):
                    raise ValueError(f"Invalid checkpoint shape: {part}")
            else:
                start=time.time()
                results=self.llm.chat([[{"role":"user","content":p}] for p in chunk],sp,use_tqdm=False)
                value=np.asarray([extract(o) for o in results],dtype=float).reshape(len(chunk),width)
                temporary=part.with_suffix(".tmp")
                with temporary.open("wb") as fh:
                    np.save(fh,value)
                temporary.replace(part)
                print(f"[{key}] {i+len(chunk)}/{len(prompts)} ({time.time()-start:.1f}s)",flush=True)
            values.append(value)
        return np.concatenate(values) if values else np.empty((0,width))

    def sampled(self, key, prompts, parse):
        if not getattr(self, "gate_checked", False):
            C.reproduction_gate(self.args.cell, self.out)
            self.gate_checked = True
        return super().sampled(key, prompts, parse)

    def p_yes(self,key,prompts):
        # The frozen T0 template includes a trailing newline. The pilot omitted it.
        if key=="holistic__yesno":
            prompts=[p+"\n" for p in prompts]
        return self._run(key,prompts,self.sp_logprob,lambda o:yes_no_mass(o,self.pos_ids,self.neg_ids),2)


def anchors(rows, rng):
    b = B.build(rows[0]["_cell"])
    field = b.get("item_field", "story" if "story" in rows[0] else "text")
    positive, negative = [r for r in rows if r["y"] == 1], [r for r in rows if r["y"] == 0]
    result, tags = [], []
    for _ in range(R.K_ANCHOR):
        p, n = dict(rng.choice(positive)), dict(rng.choice(negative))
        s = dict(n)
        s[field] = R.scramble([p[field], n[field]], rng)
        # Base anchors only: replace every alias of the item, retaining context fields.
        if field != "text":
            s["text"] = s[field]
        result.extend([p, n, s]); tags.extend(["anchor_pos", "anchor_neg", "anchor_scram"])
    return result, tags


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--cell", required=True)
    p.add_argument("--out-dir")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--gate-only", action="store_true")
    args, _ = p.parse_known_args()
    if args.cell in B.PILOT_BUILDERS:
        raise ValueError("Pilot cells belong to the existing handoff chains; this entrypoint does not overwrite them")
    out = Path(args.out_dir) if args.out_dir else C.OUT / args.cell
    if not B.build(args.cell).get("scoring_ready",True):
        raise ValueError(f"{args.cell}: stored-bank CPU analysis only; historical scoring prompt is not recovered")
    from scaling_holistic import apply_document_view
    apply_document_view(B.build(args.cell))
    b, frame, manifest = C.validate_builder(args.cell, out)
    print(json.dumps({k: manifest[k] for k in ("cell", "n_E", "n_groups", "n_V", "K", "sha256")}), flush=True)
    if args.dry_run:
        print("PREFLIGHT_DONE", args.cell, flush=True)
        return
    if args.gate_only:
        print(json.dumps(C.reproduction_gate(args.cell, out, b, frame)), flush=True)
        return
    for row in b["rows"]:
        row["_cell"] = args.cell
    R.BUILDERS = B.BUILDERS
    R.Scorer = CheckedScorer
    R.anchors_for = anchors
    original_para=R.gen_paraphrases
    def strict_para(llm, sp, blocks, directory):
        generated=original_para(llm,sp,blocks,directory)
        for block in blocks:
            for c in block["crits"]:
                key=f"{block['tag']}::{c['id']}"
                generated[key]=[g for g in generated.get(key,[])
                                if R._norm(g["name"]) != R._norm(c["name"])
                                and len(g["desc"]) <= 1.5*max(len(c["desc"]),1)]
        C.atomic_json(directory/"para.json",generated)
        return generated
    R.gen_paraphrases=strict_para
    R.main()
    C.reproduction_gate(args.cell, out, b, frame)
    print("SCALING_RUN_DONE", args.cell, flush=True)


if __name__ == "__main__":
    main()
