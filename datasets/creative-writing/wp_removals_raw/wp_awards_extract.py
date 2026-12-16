import functools,gzip,json,subprocess
print=functools.partial(print,flush=True)
HERE="/lfs/skampere3/0/alexspan/data/reddit_dumps"
out=gzip.open(f"{HERE}/wp_toplevel_awards.jsonl.gz","wt")
n=kept=gilded=awarded=0
p=subprocess.Popen(["zstd","-dc","--long=31",f"{HERE}/reddit/subreddits25/WritingPrompts_comments.zst"],stdout=subprocess.PIPE)
for line in p.stdout:
    n+=1
    try: d=json.loads(line)
    except Exception: continue
    if not str(d.get("parent_id","")).startswith("t3_"): continue
    g=d.get("gilded") or 0
    a=d.get("total_awards_received") or 0
    s=d.get("score")
    kept+=1
    if g: gilded+=1
    if a: awarded+=1
    if g or a:
        out.write(json.dumps({"id":d["id"],"link_id":d.get("link_id"),"created_utc":d.get("created_utc"),
                              "score":s,"gilded":g,"total_awards_received":a,
                              "removed":(d.get("body") in ("[removed]","[deleted]"))})+"\n")
out.close(); p.stdout.close(); p.wait()
print(f"top-level comments {kept:,}: gilded {gilded:,} ({gilded/kept:.2%}), any-award {awarded:,} ({awarded/kept:.2%})")
