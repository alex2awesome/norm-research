#!/usr/bin/env python3
"""Read-only, resumable GraphQL join for PR authors. Never queries outcome fields."""
import csv
import datetime as dt
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/"outputs/residual_battery/scaling/inputs"


def main():
    target=list(csv.DictReader((OUT/"code_v3_author_targets.csv").open()))
    path=OUT/"code_v3_authors.jsonl"
    done={r["id"] for r in map(json.loads,path.read_text().splitlines())} if path.exists() else set()
    target=[r for r in target if r["row_id"] not in done]
    for start in range(0,len(target),40):
        batch=target[start:start+40]
        query="query { "+" ".join(
            f'r{i}: repository(owner:{json.dumps(r["owner"])}, name:{json.dumps(r["repo"])}) '
            '{ pullRequest(number:'+str(int(r["pr_number"]))+
            ') { author { login } } }' for i,r in enumerate(batch))+" }"
        p=subprocess.run(["gh","api","graphql","-f","query="+query],capture_output=True,text=True,timeout=120)
        try:
            j=json.loads(p.stdout)
        except ValueError:
            raise RuntimeError("GitHub query failed: "+p.stderr[:400])
        if not j.get("data"):
            raise RuntimeError("GitHub query did not return data: "+str(j.get("errors"))[:400])
        with path.open("a") as fh:
            for i,r in enumerate(batch):
                pr=(j["data"].get(f"r{i}") or {}).get("pullRequest") or {}
                author=(pr.get("author") or {}).get("login")
                fh.write(json.dumps(dict(id=r["row_id"],owner=r["owner"],repo=r["repo"],
                                         author=author,source="GitHub GraphQL pullRequest.author.login",
                                         retrieved_utc=dt.datetime.now(dt.timezone.utc).isoformat()))+"\n")
        print("AUTHOR_JOIN",min(start+40,len(target)),"/",len(target),flush=True)
        time.sleep(1)
    print("AUTHOR_JOIN_DONE",flush=True)


if __name__=="__main__":
    main()
