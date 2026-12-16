import json, numpy as np
R = json.load(open("_fig13_capability.json")); RO = R["readout"]; DM = json.load(open("_fig13_capability_data.json"))["models"]; MM = json.load(open("_fig13_more_models_data.json"))
ms = RO["models"]; x = np.array(RO["x"]); Y = np.array(RO["adjusted"]) if isinstance(RO["adjusted"], list) else np.array([RO["adjusted"][m] for m in RO["models"]]); Y = Y if Y.ndim == 2 and Y.shape[1] == 2 else np.array([[RO["adjusted"][m][q] for q in ("a", "tau")] for m in RO["models"]]); grp = np.array([DM[m]["group"] for m in ms]); line = np.array([DM[m]["line"] for m in ms])
pb = np.array([DM[m]["params_b"] if DM[m]["params_b"] else np.nan for m in ms], float); lp = np.log2(pb); op = grp == "open"; cl = grp == "closed"
rng = np.random.default_rng(3)
def ols(X, y): X = np.c_[np.ones(len(y)), X]; return np.linalg.lstsq(X, y, rcond=None)[0]
def boot(f, idx, nb=4000):
    v = []
    for _ in range(nb):
        j = idx[rng.integers(0, len(idx), len(idx))]
        try: v.append(f(j))
        except Exception: pass
    v = np.array(v); return np.nanpercentile(v, 2.5, 0), np.nanpercentile(v, 97.5, 0)
io = np.flatnonzero(op); print("open-weight models:", len(io), "closed:", int(cl.sum()))
r = lambda j: np.corrcoef(x[j], lp[j])[0, 1]; lo, hi = boot(r, io); print("r(capability, log2 parameters), open-weight: %.2f (%.2f to %.2f)" % (r(io), lo, hi))
# within family: demean by family (families with >= 2 models)
fam = [f for f in sorted(set(line[op])) if (line[op] == f).sum() >= 2]; jw = np.array([i for i in io if line[i] in fam]); print("families with two or more models:", fam, "models", len(jw))
dm = lambda v: np.array([v[i] - np.mean([v[k] for k in jw if line[k] == line[i]]) for i in jw])
xw, lw, Yw = dm(x), dm(lp), np.array([dm(Y[:, q]) for q in range(2)]).T
print("within family: r(capability, log2 parameters) = %.2f; capability per doubling of parameters = %+.1f index points" % (np.corrcoef(xw, lw)[0, 1], (xw @ lw) / (lw @ lw)))
bw = (xw @ lw) / (lw @ lw)
for q, nm in enumerate(("articulated", "tacit")):
    s_size = (Yw[:, q] @ lw) / (lw @ lw); s_cap = (Yw[:, q] @ xw) / (xw @ xw)
    print("  within family, %-11s per doubling of parameters %+.3f | per 10 capability points %+.3f | size slope expressed per 10 points (size slope / capability per doubling x 10) %+.3f" % (nm, s_size, 10 * s_cap, 10 * s_size / bw))
# between families: family means
fm = lambda v: np.array([np.mean([v[i] for i in io if line[i] == f]) for f in sorted(set(line[op]))])
print("between families (%d family means): r(capability, log2 parameters) = %.2f" % (len(fm(x)), np.corrcoef(fm(x), fm(lp))[0, 1]))
for q, nm in enumerate(("articulated", "tacit")):
    b1 = ols(lp[io], Y[io, q]); b2 = ols(x[io], Y[io, q]); b3 = ols(np.c_[lp[io], x[io]], Y[io, q])
    f3 = lambda j: ols(np.c_[lp[j], x[j]], Y[j, q])[1:] * np.array([1, 10]); lo, hi = boot(f3, io)
    r2 = lambda X: 1 - np.sum((Y[io, q] - np.c_[np.ones(len(io)), X] @ ols(X, Y[io, q])) ** 2) / np.sum((Y[io, q] - Y[io, q].mean()) ** 2)
    print("open-weight, %-11s alone: per doubling %+.3f (R2 %.2f) | per 10 points %+.3f (R2 %.2f) || jointly: per doubling %+.3f (%+.3f to %+.3f), per 10 points %+.3f (%+.3f to %+.3f) (R2 %.2f)" %
          (nm, b1[1], r2(lp[io]), 10 * b2[1], r2(x[io]), b3[1], lo[0], hi[0], 10 * b3[2], lo[1], hi[1], r2(np.c_[lp[io], x[io]])))
# all 32: slope with a closed-weight indicator
ia = np.arange(len(ms)); c = cl.astype(float)
for q, nm in enumerate(("articulated", "tacit")):
    f = lambda j: ols(np.c_[x[j], c[j]], Y[j, q])[1:] * np.array([10, 1]); b = f(ia); lo, hi = boot(f, ia)
    print("all 32, %-11s capability + closed-weight indicator: per 10 points %+.3f (%+.3f to %+.3f); closed minus open at equal capability %+.3f (%+.3f to %+.3f)  [bootstrap over models]" % (nm, b[0], lo[0], hi[0], b[1], lo[1], hi[1]))
    print("        group means: open %+.2f, closed %+.2f; capability: open %.0f to %.0f (mean %.0f), closed %.0f to %.0f (mean %.0f)" % (Y[op, q].mean(), Y[cl, q].mean(), x[op].min(), x[op].max(), x[op].mean(), x[cl].min(), x[cl].max(), x[cl].mean()))
# capability against the response to reasoning (e) and to teams (f)
C = R["capability"]; ET = MM["e_tokens"]["ladders"]
mp = {"olmo7b_think": "olmo7b_inst", "olmo32b_think": "olmo32b_inst", "gpt62solrsn": "gpt62sol", "gpt62astrarsn": "gpt62astra"}
E = {}
for k, v in ET.items():
    if v["group"] not in ("open", "closed"): continue
    m = v["model"]; cm = mp.get(m, m)
    if cm in C: E.setdefault(m, dict(x=C[cm]["x"], a=[], tau=[])); E[m]["a"].append(v["per_doubling"]["a"]["est"][0]); E[m]["tau"].append(v["per_doubling"]["tau"]["est"][0])
ex = np.array([e["x"] for e in E.values()]); ea = np.array([np.mean(e["a"]) for e in E.values()]); et = np.array([np.mean(e["tau"]) for e in E.values()]); ie = np.arange(len(ex))
print("reasoning models with a capability value:", list(E), "(OLMo 3 Think placed at the capability of its Instruct model)")
for nm, v in (("articulated", ea), ("tacit", et)):
    f = lambda j: np.corrcoef(ex[j], v[j])[0, 1]; lo, hi = boot(f, ie); print("  r(capability, %s slope per doubling of reasoning tokens) = %+.2f (%+.2f to %+.2f), n = %d" % (nm, f(ie), lo, hi, len(ie)))
F = MM["f"]; j8 = F["positions"].index("8"); mpw = {"gptoss_20b_low": "gptoss_20b", "gptoss_120b_low": "gptoss_120b"}
W = {}
for w, e in F["writers"].items():
    if e["group"] not in ("open", "closed"): continue
    cm = mpw.get(w, w.replace("agent", "")); 
    if cm in C and e["a"]["est"][j8] is not None: W[w] = (C[cm]["x"], e["a"]["est"][j8], e["tau"]["est"][j8])
wx, wa, wt = (np.array([v[i] for v in W.values()]) for i in range(3)); iw = np.arange(len(wx)); print("team writers with a capability value:", list(W))
for nm, v in (("articulated", wa), ("tacit", wt)):
    f = lambda j: np.corrcoef(wx[j], v[j])[0, 1]; lo, hi = boot(f, iw); print("  r(capability, %s change at 8 agents) = %+.2f (%+.2f to %+.2f), n = %d" % (nm, f(iw), lo, hi, len(iw)))
