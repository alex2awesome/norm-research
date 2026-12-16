#!/usr/bin/env python3
"""Orchestrator briefs that do not parse into n numbered lines, per bundle chunk, for one team run (2026-11-25).
A chunk where the agent wrote answers instead of briefs leaves its workers without an approach. usage: brief_parse_check_20261125.py <model key> [--stale]
--stale moves the output of every chunk with any unparsed brief to out/_stale (never deleted), so that the next --stage 1 lists it again."""
import importlib.util, sys, shutil, time, re
from pathlib import Path
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("st", HERE / "sonnet_teams_20261124.py"); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
key = sys.argv[1]; M, d = st.MODELS[key]; OUT = HERE / d / "out"; bad = []
# 2026-11-26: chunks of a finished run that were kept as they are (listed one per line in out/_brief_accepted.txt) are not checked again
ACC = OUT / "_brief_accepted.txt"; accepted = set(ACC.read_text().split()) if ACC.exists() else set()
for f in sorted(OUT.glob("*__brief*__c*.txt")):
    if f.name in accepted: continue
    n = int(re.search(r"__brief(\d+)__", f.name).group(1))
    parts = st.MARK.split(f.read_text(errors="replace")); jobs = list(zip(parts[1::2], parts[2::2]))
    ok = sum(1 for _, t in jobs if all(st.briefs_of(re.sub(r"(?m)^@@@END.*$", "", t).strip(), n)))
    if ok < len(jobs): bad.append(f); print("%-45s %d of %d parse" % (f.name, ok, len(jobs)))
print("%s: %d brief chunks with unparsed briefs" % (key, len(bad)))
if "--stale" in sys.argv:
    S = OUT / "_stale"; S.mkdir(exist_ok=True)
    for f in bad: shutil.move(str(f), str(S / ("%s.%s" % (f.name, time.strftime("%H%M%S")))))
    print("moved to", S)
