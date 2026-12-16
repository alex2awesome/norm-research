#!/usr/bin/env python3
"""Kept-side for WP removal cell: top-level, non-removed, body-intact comments
from (a) the SAME threads as the 414 recovered removals (contrast pairs) and
(b) a stable-hash 2% sample of all threads 2015-2018 (background universe)."""
import functools, gzip, hashlib, json, subprocess
print = functools.partial(print, flush=True)
HERE = "/lfs/skampere3/0/alexspan/data/reddit_dumps"
DUMP = f"{HERE}/reddit/subreddits25/WritingPrompts_comments.zst"

target_threads = set()
fh = gzip.open(f"{HERE}/wp_recovered_final.jsonl.gz", "rt")
import re
while True:
    l = fh.readline()
    if not l:
        break
    r = json.loads(l)
    m = re.search(r"/comments/([a-z0-9]+)", r["url"])
    if m:
        target_threads.add("t3_" + m.group(1))
print(f"{len(target_threads)} recovery threads")

LO, HI = 1420070400, 1527811200  # 2015-01 .. 2018-06
out = gzip.open(f"{HERE}/wp_kept_sample.jsonl.gz", "wt")
n = kept = 0
p = subprocess.Popen(["zstd", "-dc", "--long=31", DUMP], stdout=subprocess.PIPE)
for line in p.stdout:
    n += 1
    try:
        d = json.loads(line)
    except Exception:
        continue
    par = str(d.get("parent_id") or "")
    if not par.startswith("t3_"):
        continue
    cu = int(d.get("created_utc") or 0)
    body = d.get("body") or ""
    if body in ("", "[removed]", "[deleted]"):
        continue
    lid = str(d.get("link_id") or "")
    same_thread = lid in target_threads
    in_sample = LO <= cu < HI and int(hashlib.md5(("wpk::" + d["id"]).encode()).hexdigest()[:8], 16) % 50 == 0
    if not (same_thread or in_sample):
        continue
    kept += 1
    out.write(json.dumps({"id": d["id"], "link_id": lid, "created_utc": cu,
                          "score": d.get("score"), "body": body,
                          "same_thread_as_removal": same_thread}) + "\n")
out.close()
p.stdout.close(); p.wait()
print(f"kept: {kept:,} of {n:,} rows")
