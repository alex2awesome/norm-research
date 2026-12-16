#!/usr/bin/env python3
"""Expertise-gradient test, step 1 (sk3, streams the raw Stack Exchange dump; 2026-11-20).
For every decider in the given id file (one user id per line), write every post they made: post id, type (1 question, 2 answer),
creation date, and the tags of the question (an answer's tags are its parent question's). Two passes over Posts.xml:
pass 1 stores the tags of every question; pass 2 keeps the deciders' posts.
  python3 extract_decider_history.py <Posts.xml> <decider_ids.txt> <out.csv>"""
import csv, sys, time
import xml.etree.ElementTree as ET
src, ids_f, out = sys.argv[1:4]; dec = {l.strip() for l in open(ids_f) if l.strip() and l.strip() != "-1"}
t0 = time.time(); tags = {}
for _, el in ET.iterparse(src, events=("end",)):
    if el.tag == "row" and el.get("PostTypeId") == "1": tags[el.get("Id")] = el.get("Tags") or ""
    el.clear()
print(f"pass 1: {len(tags)} questions in {time.time() - t0:.0f}s", flush=True); n = 0
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["user_id", "post_id", "post_type", "creation_date", "parent_id", "tags", "score"])
    for _, el in ET.iterparse(src, events=("end",)):
        if el.tag == "row" and el.get("OwnerUserId") in dec and el.get("PostTypeId") in ("1", "2"):
            pt = el.get("PostTypeId"); par = el.get("ParentId") or ""
            w.writerow([el.get("OwnerUserId"), el.get("Id"), pt, el.get("CreationDate"), par, tags.get(el.get("Id") if pt == "1" else par, ""), el.get("Score")]); n += 1
        el.clear()
print(f"DECIDER_HISTORY_DONE {n} posts by {len(dec)} deciders in {time.time() - t0:.0f}s", flush=True)
