import hashlib, sys
import score_bank_ext as E
for t in E.G.BASE:
    s = E.spec(t); it = [i for i in E.load_items(t, []) if i["kind"] == "real"][0]
    h = hashlib.md5()
    for m in s["base"]: h.update(s["p_base"](it, E.BLOCK_D(m)).encode())
    for c in s["mined"]: h.update(s["p_mined"](it, E.BLOCK_I(c)).encode())
    print(t, h.hexdigest())
