#!/usr/bin/env python3
"""Experiment A data step (prereg §2): recover DECIDER identities for the Stack Exchange cells.

The processed populations carry the ANSWERER's OwnerUserId (or none at all) but never the
ASKER's, and the asker is the decider for "accepted answer".  This streams the raw dumps on sk3
once and writes one small CSV per site:

  math.SE  datasets/math/stackexchange/raw_dump/Posts.xml (5.8 GB, streamed with iterparse)
           for every question_id in the v2_va population (accepted / vote cells) and the
           mathse_bounty population: asker OwnerUserId, question CreationDate, AcceptedAnswerId;
           for every answer_id: answerer OwnerUserId, answer CreationDate.
           Bounty offerer: from the bounty population jsonl if it carries the vote UserId,
           else from Votes.xml (VoteTypeId=8) inside math.stackexchange.com.7z (needs 7z).
  SO       questions parquet (OwnerUserId is in the raw parquet, dropped at build time): asker id
           for every question in datasets/stackoverflow-votes/va/population.csv.gz.

Outputs: outputs/residual_battery/deciders/{mathse_posts.csv, mathse_bounty_offerer.csv, so_askers.csv}
CPU only; run detached on sk3:  python extract_se_deciders.py --site mathse|so|all
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree as ET

REPO = Path(os.environ.get("NR_REPO", "/lfs/skampere3/0/alexspan/norm-research"))
DATA = Path("/lfs/skampere3/0/alexspan/data")
OUT = REPO / "outputs" / "residual_battery" / "deciders"
OUT.mkdir(parents=True, exist_ok=True)


def _ids(csv_gz, col):
    import pandas as pd
    d = pd.read_csv(csv_gz, usecols=[col])
    return set(str(int(x)) for x in d[col].dropna().astype(int))


def mathse_posts():
    qids = _ids(REPO / "datasets/math-stackexchange/v2_va/population.csv.gz", "question_id")
    aids = _ids(REPO / "datasets/math-stackexchange/v2_va/population.csv.gz", "answer_id")
    bq = _ids(REPO / "datasets/math-se/mathse_bounty/population.csv.gz", "question_id")
    ba = _ids(REPO / "datasets/math-se/mathse_bounty/population.csv.gz", "answer_id")
    qids |= bq; aids |= ba
    print(f"[mathse] need {len(qids)} questions, {len(aids)} answers", flush=True)
    src = REPO / "datasets/math/stackexchange/raw_dump/Posts.xml"
    out = OUT / "mathse_posts.csv"
    t0 = time.time(); n = 0; hit = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["post_id", "post_type", "parent_id", "owner_user_id", "creation_date", "accepted_answer_id", "score"])
        for _ev, el in ET.iterparse(str(src), events=("end",)):
            if el.tag != "row":
                continue
            n += 1
            pid = el.get("Id"); pt = el.get("PostTypeId")
            if (pt == "1" and pid in qids) or (pt == "2" and pid in aids):
                w.writerow([pid, pt, el.get("ParentId", ""), el.get("OwnerUserId", ""), el.get("CreationDate", ""),
                            el.get("AcceptedAnswerId", ""), el.get("Score", "")])
                hit += 1
            el.clear()
            if n % 2_000_000 == 0:
                print(f"[mathse] {n:,} rows scanned, {hit} hits, {time.time() - t0:.0f}s", flush=True)
    print(f"[mathse] DONE {hit} rows -> {out} ({time.time() - t0:.0f}s)", flush=True)


def mathse_bounty_offerer():
    """Bounty offerer = UserId on the VoteTypeId=8 (BountyStart) vote row of the question."""
    out = OUT / "mathse_bounty_offerer.csv"
    bq = _ids(REPO / "datasets/math-se/mathse_bounty/population.csv.gz", "question_id")
    # 1) the manual-population jsonl may already carry it
    src = DATA / "se_dumps" / "mathse_bounty_manual_population.jsonl.gz"
    found = {}
    keys_seen = set()
    if src.exists():
        for line in gzip.open(src, "rt"):
            r = json.loads(line)
            keys_seen |= set(r.keys())
            qid = str(r.get("qid") or r.get("question_id") or "")
            for k in ("bounty_user_id", "offerer", "offerer_user_id", "bounty_userid", "UserId", "user_id"):
                if k in r and qid:
                    found[qid] = str(r[k])
    print(f"[bounty] jsonl keys: {sorted(keys_seen)[:40]}; offerer found for {len(found)}/{len(bq)}", flush=True)
    if len(found) < len(bq) // 2:
        # 2) stream Votes.xml out of the 7z without extracting to disk
        arc = DATA / "se_dumps" / "math.stackexchange.com.7z"
        ext = DATA / "se_dumps" / "mathse_extracted" / "Votes.xml"
        if ext.exists():
            stream = open(ext, "rb")
        else:
            exe = next((e for e in ("7z", "7za", "7zr") if subprocess.run(["which", e], capture_output=True).returncode == 0), None)
            if exe is None:
                print("[bounty] no 7z binary and no extracted Votes.xml; skipping offerer", flush=True)
                return
            stream = subprocess.Popen([exe, "e", "-so", str(arc), "Votes.xml"], stdout=subprocess.PIPE).stdout
        n = 0
        for _ev, el in ET.iterparse(stream, events=("end",)):
            if el.tag == "row":
                n += 1
                if el.get("VoteTypeId") == "8" and el.get("PostId") in bq:
                    found[el.get("PostId")] = el.get("UserId", "")
                el.clear()
        print(f"[bounty] Votes scan {n:,} rows; offerer found for {len(found)}/{len(bq)}", flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["question_id", "offerer_user_id"])
        for q, u in found.items():
            w.writerow([q, u])
    print(f"[bounty] DONE -> {out}", flush=True)


def so_askers():
    import pandas as pd
    pop = pd.read_csv(REPO / "datasets/stackoverflow-votes/va/population.csv.gz", usecols=["group"])
    qids = set(pop["group"].astype(int).tolist())
    cands = list(DATA.rglob("so_python_questions.parquet")) + list(REPO.rglob("so_python_questions.parquet"))
    if not cands:
        print("[so] so_python_questions.parquet not found under data/ or the repo; skipping", flush=True)
        return
    src = cands[0]
    print(f"[so] reading {src} for {len(qids)} questions", flush=True)
    cols = ["Id", "OwnerUserId", "CreationDate", "AcceptedAnswerId", "Score", "ViewCount"]
    try:
        q = pd.read_parquet(src, columns=cols)
    except Exception as e:  # noqa: BLE001
        print(f"[so] parquet read failed ({type(e).__name__}: {e}); retrying without column filter", flush=True)
        q = pd.read_parquet(src)
        q = q[[c for c in cols if c in q.columns]]
    q = q[q["Id"].astype(int).isin(qids)]
    q.rename(columns={"Id": "question_id", "OwnerUserId": "asker_user_id", "CreationDate": "q_creation",
                      "AcceptedAnswerId": "accepted_answer_id"}, inplace=True)
    q.to_csv(OUT / "so_askers.csv", index=False)
    print(f"[so] DONE {len(q)} questions -> {OUT / 'so_askers.csv'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="all", choices=["mathse", "so", "all"])
    a = ap.parse_args()
    if a.site in ("mathse", "all"):
        mathse_posts()
        mathse_bounty_offerer()
    if a.site in ("so", "all"):
        so_askers()
    print("EXTRACT_DONE", flush=True)
