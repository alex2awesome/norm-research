"""Frozen T0 document view for F (same 1,024-token Llama document budget)."""
import os
import gzip
import hashlib
import json
import sys
from pathlib import Path

import scaling_builders as B


def apply_document_view(builder):
    docs=builder["holistic"]["docs"]
    digest=hashlib.sha256()
    for key,text in docs.items():
        for value in (str(key),text):
            data=value.encode();digest.update(str(len(data)).encode()+b":"+data)
    raw_sha=digest.hexdigest()
    cache=B.ROOT/"outputs/residual_battery/scaling/inputs"/f"{builder['cell']}.t0_docs.jsonl.gz"
    if cache.exists():
        with gzip.open(cache,"rt") as fh:
            meta=json.loads(next(fh))["meta"]
            cut={r["id"]:r["text"] for r in map(json.loads,fh)}
        assert meta["raw_docs_sha256"]==raw_sha, "Frozen T0 document source changed"
        assert set(cut)==set(docs), "Frozen T0 document IDs changed"
        builder["holistic"].update(docs=cut,document_view=meta["document_view"],n_truncated=meta["n_truncated"])
        return builder
    if "/gemma4/" in sys.executable:
        raise FileNotFoundError("Prepare the frozen T0 document view with ai_usage Python first: "+str(cache))
    from transformers import AutoTokenizer, __version__ as transformers_version
    candidates = [Path(os.environ.get("RESIDUAL_T0_TOKENIZER", "/nonexistent")),
                  B.ROOT/"outputs/residual_battery/scaling/tokenizers/llama8b",
                  Path("/lfs/skampere3/0/shared_hf_cache/models--meta-llama--Llama-3.1-8B/snapshots/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b")]
    path=next((p for p in candidates if (p/"tokenizer.json").exists()),None)
    if path is None:
        raise FileNotFoundError("Frozen T0 Llama-3.1-8B tokenizer is unavailable")
    tokenizer=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
    cut={};truncated=0
    for key,text in docs.items():
        tokens=tokenizer.encode(text,add_special_tokens=False)
        truncated += len(tokens)>1024
        cut[key]=tokenizer.decode(tokens[:1024])
    builder["holistic"]["docs"]=cut
    builder["holistic"]["document_view"]="fusion/t0_templates.json: Llama-3.1-8B encode, first 1024 tokens, decode"
    builder["holistic"]["n_truncated"]=truncated
    meta=dict(raw_docs_sha256=raw_sha,n_truncated=truncated,
              document_view=builder["holistic"]["document_view"],transformers_version=transformers_version,
              reason="Freeze T0's original decoder output before scoring; v4/v5 BPE whitespace cleanup differs.")
    cache.parent.mkdir(parents=True,exist_ok=True)
    temporary=cache.with_name(cache.name+".tmp")
    with gzip.open(temporary,"wt") as fh:
        fh.write(json.dumps(dict(meta=meta))+"\n")
        for key,text in cut.items():fh.write(json.dumps(dict(id=str(key),text=text))+"\n")
    temporary.replace(cache)
    return builder
