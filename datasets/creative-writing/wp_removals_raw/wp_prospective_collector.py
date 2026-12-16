#!/usr/bin/env python3
"""Prospective r/WritingPrompts comment collector (runs on sk3).

Leg A (every 180s): poll old.reddit.com/r/WritingPrompts/comments/ (live
comment stream, SSR bodies). Capture every comment: id, link_id, author,
created, body text. Append-only wp_prospective/captures.jsonl.gz.

Leg B (every 6h): comments captured >=5 days ago and unlabeled -> LIVE
old.reddit permalink check (Arctic Shift lags on removal state). state =
live / removed ([removed] body) / absent (dropped from page = removed or
author-deleted; disambiguate later via Arctic Shift once it re-ingests).
Append-only wp_prospective/labels.jsonl.gz.
"""
import functools, gzip, html, json, os, re, time, urllib.request
print = functools.partial(print, flush=True)
HERE = "/lfs/skampere3/0/alexspan/data/reddit_dumps/wp_prospective"
os.makedirs(HERE, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36 norm-research-academic "
      "(contact: contact@example.org)"}
POLL = 180
LABEL_EVERY = 6 * 3600
LABEL_AGE = 5 * 86400

def fetch(url, headers=UA, t=60):
    for a in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=t).read().decode(errors="ignore")
        except Exception as e:
            time.sleep(120 if "429" in str(e) else 20)
    return ""

THING = re.compile(r'<div class=" thing id-t1_([a-z0-9]+)[^"]*comment[^"]*"(.*?)(?=<div class=" thing |<div class="nav-buttons)', re.S)
ATTR = re.compile(r'data-([a-z-]+)="([^"]*)"')

def parse_stream(h):
    out = []
    for m in THING.finditer(h):
        cid, seg = m.group(1), m.group(2)
        attrs = dict(ATTR.findall(h[m.start():m.start() + 1500]))
        b = re.search(r'<div class="md">(.*?)</div>\s*</div>', seg, re.S)
        body = None
        if b:
            body = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", b.group(1))).strip())
        t = re.search(r'datetime="([^"]+)"', seg)
        perma = attrs.get("permalink", "")
        lm = re.search(r"/comments/([a-z0-9]+)/", perma)
        out.append({"id": cid, "link_id": lm.group(1) if lm else None,
                    "author": attrs.get("author"), "permalink": perma,
                    "created_iso": t.group(1) if t else None, "body": body})
    return out



def read_captures_resilient():
    """Yield capture rows even past truncated gzip members (kill-mid-write).
    2026-08-21 fix: a member truncated by the Aug-17 restart made the plain
    GzipFile read die at ~row 282, permanently hiding every later capture
    from Leg B. Resync on the next gzip magic and keep reading."""
    import zlib
    raw = open(f"{HERE}/captures.jsonl.gz", "rb").read()
    offs, i = [], 0
    while True:
        j = raw.find(b"\x1f\x8b\x08", i)
        if j < 0:
            break
        offs.append(j)
        i = j + 1
    seen_ids = set()
    for o in offs:
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        txt = b""
        try:
            for k in range(o, len(raw), 65536):
                txt += d.decompress(raw[k:k + 65536])
                if d.eof:
                    break
        except Exception:
            pass  # truncated member: keep the salvaged prefix
        for line in txt.split(b"\n"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("id") and r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                yield r

seen = set()
seen_f = f"{HERE}/seen_ids.txt"
if os.path.exists(seen_f):
    seen = set(open(seen_f).read().split())
labeled = set()
if os.path.exists(f"{HERE}/labels.jsonl.gz"):
    try:
        for l in gzip.open(f"{HERE}/labels.jsonl.gz", "rt"):
            labeled.add(json.loads(l)["id"])
    except Exception:
        pass
print(f"start: {len(seen)} seen, {len(labeled)} labeled")
last_label = 0
cap_f = gzip.open(f"{HERE}/captures.jsonl.gz", "ab")
seen_fh = open(seen_f, "a")
polls = caught = 0
while True:
    try:
        h = fetch("https://old.reddit.com/r/WritingPrompts/comments/")
        rows = parse_stream(h)
        new = [r for r in rows if r["id"] not in seen and r["body"]]
        now = int(time.time())
        for r in new:
            r["captured_at"] = now
            cap_f.write((json.dumps(r) + "\n").encode())
            seen.add(r["id"])
            seen_fh.write(r["id"] + "\n")
        if new:
            cap_f.flush(); seen_fh.flush()
        caught += len(new)
        polls += 1
        if polls % 20 == 0:
            print(f"poll {polls}: +{len(new)} now, {caught} total captured")
        if time.time() - last_label > LABEL_EVERY:
            last_label = time.time()
            due = []
            try:
                for r in read_captures_resilient():
                    if r["captured_at"] < time.time() - LABEL_AGE and r["id"] not in labeled:
                        due.append(r)
            except Exception:
                pass
            if due:
                print(f"labeling {len(due)} via live old.reddit permalinks")
                lab_f = gzip.open(f"{HERE}/labels.jsonl.gz", "ab")
                for r in due:
                    h2 = fetch("https://old.reddit.com" + r["permalink"])
                    if not h2:
                        continue
                    state = "absent"
                    m = re.search(r"id-t1_" + r["id"], h2)
                    if m:
                        b = re.search(r'<div class="md">(.*?)</div>', h2[m.start():m.start() + 30000], re.S)
                        t2 = re.sub(r"<[^>]+>|\s+", " ", b.group(1)).strip() if b else ""
                        state = "removed" if t2 in ("[removed]", "[deleted]") else "live"
                    lab_f.write((json.dumps({"id": r["id"], "checked_at": int(time.time()),
                                             "state": state,
                                             "removed": state in ("absent", "removed")}) + "\n").encode())
                    labeled.add(r["id"])
                    time.sleep(4)
                lab_f.close()
                print("labeling pass done")
    except Exception as e:
        print("loop error:", str(e)[:120])
    time.sleep(POLL)
