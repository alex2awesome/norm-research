#!/usr/bin/env python3
"""CPU smoke test of every second-wave port on the current machine: registry loads, spec(), refs(), pools(), generator prompts.
  T2_STRICT=1 python3 smoke_ports.py [task ...]"""
import sys
import tasks2 as T2, gen_spec as G
print("REG", sorted(T2.REG)); print("GEN", sorted(T2.GEN))
for t in sys.argv[1:] or sorted(T2.REG):
    try:
        T = T2.get(t); sp = T["spec"](); r = T["refs"](); P = T["pools"]()
        print("OK   %-32s base %3d mined %3d refs %3d pools %3d dense %s" % (t, len(sp["base"]), len(sp["mined"]), len(r), len(P), str(T["dense"][0])[-60:]))
    except Exception as e:
        print("FAIL %-32s %s: %s" % (t, type(e).__name__, str(e)[:160]))
for ps in sorted(T2.GEN):
    try:
        P = G.load_pools(ps); n = len(G.user_msg(ps, P[0])) if P else 0
        print("GEN  %-18s pools ready %3d  first user message %d chars" % (ps, len(P), n))
    except Exception as e:
        print("GENFAIL %-18s %s: %s" % (ps, type(e).__name__, str(e)[:140]))
