# Is the generated-text result one "better" axis that the criteria stop resolving? Three checks on existing scores (2026-11-19).
#  1. full-model score as a function of criteria score, by source group: one axis => one common curve
#  2. slope of the full-model score on the criteria score WITHIN a prompt's candidates, by group, against the slope among human texts
#  3. tacit value recomputed against a flexible monotone curve (isotonic) fitted on human texts instead of a straight line
import sys, json, numpy as np, collections
HERE="/Users/spangher/Projects/stanford-research/norm-research/methods/taste_decomposition/rung2/pools_ext"; sys.path.insert(0,HERE)
import sizes_readout_lib as L
from sklearn.isotonic import IsotonicRegression
TAGS=tuple(L.TAGS)+tuple(f"ptx{i}" for i in range(1,40))+("ptx7h",)+tuple(f"cfs{i}" for i in range(1,9))
PRE=["llama1b_base","llama3b_base","llama8b_base","llama70b_base","qwen3b_base","qwen7b_base","qwen14b_base","qwen32b_base","qwen72b_base","qwen3_4b_base","qwen3_8b_base","qwen3_14b_base","gemma1b_pt","gemma4b_pt","gemma12b_pt","gemma27b_pt","olmo7b_base","olmo32b_base"]
POST=["llama1b","llama3b","llama8bi","llama70b","qwen3b","qwen7b","qwen14b","qwen32b","qwen72b","qwen3_4b","qwen3_8b","qwen3_14b","gemma1b","gemma4b","gemma12b","gemma27b","olmo7b_inst","olmo32b_inst"]
G={"pretrained (doc)":[m+"__doc" for m in PRE],"post-trained (doc)":[m+"__doc" for m in POST],"post-trained open (chat)":["llama8bi","qwen3b","qwen7b","qwen14b","qwen32b","gemma12b","llama70b","qwen72b","llama1b","llama3b","gemma4b","gemma27b"],
   "closed-weight (chat)":["haiku55","sonnet55","opus55","fable52","gptluna","codex","gptastra"]}
EDGES=[-9,-1.5,-1,-.5,0,.5,1,1.5,9]; LAB=["<-1.5","-1.5..-1","-1..-.5","-.5..0","0..+.5","+.5..+1","+1..+1.5",">+1.5"]
curve=collections.defaultdict(lambda: [[] for _ in LAB]); slopes=collections.defaultdict(list); bs=[]; pick=collections.defaultdict(lambda: collections.defaultdict(list))
for task in L.TASKS:
    d=L.load(task,tags=TAGS)
    if d is None: continue
    a,zd,tau,A,pid,fam,real,b,sd=d["a"],d["zd"],d["tau"],d["A"],d["pid"],d["fam"],d["real"],d["b"],d["sd_resid"]; bs.append(b)
    iso=IsotonicRegression(out_of_bounds="clip").fit(a[real],zd[real]); r=zd-iso.predict(a); tiso=(r-r[real].mean())/r[real].std()
    # binned-mean (non-monotone allowed) curve on human rows
    q=np.quantile(a[real],np.linspace(0,1,11)); q[0]-=1e-6; q[-1]+=1e-6; bm=np.array([zd[real][(a[real]>q[i])&(a[real]<=q[i+1])].mean() for i in range(10)]); cen=np.array([a[real][(a[real]>q[i])&(a[real]<=q[i+1])].mean() for i in range(10)])
    r2=zd-np.interp(a,cen,bm); tbin=(r2-r2[real].mean())/r2[real].std()
    for i,(lo,hi) in enumerate(zip(EDGES[:-1],EDGES[1:])):
        m=real&(a>lo)&(a<=hi)
        if m.sum()>=5: curve["human texts"][i].append(zd[m].mean())
    for g,S in G.items():
        mg=np.isin(fam,S)
        for i,(lo,hi) in enumerate(zip(EDGES[:-1],EDGES[1:])):
            m=mg&(a>lo)&(a<=hi)
            if m.sum()>=20: curve[g][i].append(zd[m].mean())
        for s in S:
            ms=fam==s
            if ms.sum()<80: continue
            sl=[]; pt=[]; pi=[]; pb=[]
            for u in np.unique(pid[ms]):
                qx=np.flatnonzero(ms&(pid==u))
                if len(qx)<4: continue
                x=a[qx]-a[qx].mean(); y=zd[qx]-zd[qx].mean()
                if x.var()>1e-9: sl.append((x*y).sum()/(x*x).sum())
                k=A[qx]==A[qx].max(); pt.append(tau[qx][k].mean()-tau[qx].mean()); pi.append(tiso[qx][k].mean()-tiso[qx].mean()); pb.append(tbin[qx][k].mean()-tbin[qx].mean())
            if len(sl)>=20: slopes[g].append((task,s,float(np.mean(sl)),float(np.median(sl)),float(np.mean(np.array(sl)<0)),b)); pick[g]["linear"].append(np.mean(pt)); pick[g]["isotonic"].append(np.mean(pi)); pick[g]["binned"].append(np.mean(pb))
print("1. Mean full-model score by criteria score (both in s.d. of human texts; mean over the nine tasks, bins with enough texts)")
print("%-26s"%"criteria score bin"+" ".join("%9s"%l for l in LAB))
for g in ["human texts"]+list(G):
    print("%-26s"%g+" ".join(("%+9.2f"%np.mean(v) if len(v)>=5 else "%9s"%".") for v in curve[g]))
print("\n2. Slope of the full-model score on the criteria score. Among human texts (across items): %.2f on average (%.2f to %.2f by task)."%(np.mean(bs),min(bs),max(bs)))
print("%-26s %6s %12s %12s %16s %22s"%("within one prompt's drafts","n","mean slope","median","share negative","share of source-tasks < 0"))
for g in G:
    R=slopes[g]; print("%-26s %6d %+12.2f %+12.2f %15.0f%% %21.0f%%"%(g,len(R),np.mean([r[2] for r in R]),np.mean([r[3] for r in R]),100*np.mean([r[4] for r in R]),100*np.mean([r[2]<0 for r in R])))
print("\n3. Tacit value of the pick: straight-line calibration on human texts vs a flexible monotone curve vs a free binned curve")
print("%-26s %10s %10s %10s"%("","linear","isotonic","binned"))
for g in G: print("%-26s %+10.2f %+10.2f %+10.2f"%(g,np.mean(pick[g]["linear"]),np.mean(pick[g]["isotonic"]),np.mean(pick[g]["binned"])))
json.dump(dict(curve={g:[float(np.mean(v)) if len(v)>=5 else None for v in curve[g]] for g in curve},bins=LAB,slopes={g:slopes[g] for g in slopes},pick={g:{k:float(np.mean(v)) for k,v in pick[g].items()} for g in pick}),open(HERE+"/../../results/goodhart_v2/pool_plane_one_vector_check.json","w"),indent=1)
