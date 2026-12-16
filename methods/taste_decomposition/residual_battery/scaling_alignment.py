"""Explicit criterion-id alignment for the citation pilot's historical order."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]


def canonical_order(cell,tag,fallback):
    if cell!="peer_revealed" or tag=="base":return list(fallback)
    p=ROOT/"methods/taste_decomposition/closure/peer_revealed"/f"peer_revealed_{tag}_routing_final.json"
    return [r["blind_id"] for r in json.loads(p.read_text())["final"] if r["final_route"]=="A"]


def column_indices(stored,expected):
    stored=list(map(str,stored));expected=list(map(str,expected))
    if len(set(stored))!=len(stored) or len(set(expected))!=len(expected) or set(stored)!=set(expected):
        raise ValueError("Criterion IDs differ or are duplicated; a positional permutation cannot repair this bank")
    pos={key:i for i,key in enumerate(stored)}
    return [pos[key] for key in expected]
