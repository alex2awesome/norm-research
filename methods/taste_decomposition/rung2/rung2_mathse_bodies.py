#!/usr/bin/env python3
"""Fetch question TITLE + BODY (plain text, MathJax kept) for the rung-2 Math.SE pools
from the math.stackexchange Posts.xml dump (sk3). Streams the file line by line; every
<row .../> is on one line in the SE dumps. Output: rung2_mathse_bodies.json {qid: {title, body}}.

  HOME=/lfs/skampere3/0/alexspan python3 rung2_mathse_bodies.py rung2_mathse_qids.json \
      /lfs/skampere3/0/alexspan/norm-research/datasets/math-stackexchange/raw_dump/Posts.xml
"""
import html, json, re, sys, time
from xml.etree import ElementTree as ET

qids = set(json.load(open(sys.argv[1]))); posts = sys.argv[2]
out, t0, n = {}, time.time(), 0
pat = re.compile(r' Id="(\d+)" ')
with open(posts, encoding="utf-8", errors="replace") as f:
    for line in f:
        n += 1
        if 'PostTypeId="1"' not in line:
            continue
        m = pat.search(line)
        if not m or m.group(1) not in qids:
            continue
        at = ET.fromstring(line.strip()).attrib
        body = html.unescape(re.sub(r"<[^>]+>", " ", at.get("Body", "")))
        body = re.sub(r"[ \t]+", " ", body); body = re.sub(r"\n\s*\n+", "\n\n", body).strip()
        out[m.group(1)] = dict(title=html.unescape(at.get("Title", "")), body=body[:6000], tags=at.get("Tags", ""))
        if len(out) == len(qids):
            break
        if n % 5_000_000 == 0:
            print(f"{n:,} lines, {len(out)}/{len(qids)} found, {time.time() - t0:.0f}s", flush=True)
json.dump(out, open("rung2_mathse_bodies.json", "w"), indent=1)
print(f"MATHSE_BODIES_DONE {len(out)}/{len(qids)} in {time.time() - t0:.0f}s", flush=True)
