# Same-group human control for the ladder tasks that carry the training effect (Reedsy stories, Stack Overflow), 2026-11-19.
# Human reference rows (400 per task, the rows that define both axes) grouped by contest / question; the same pick and the same within-group
# slope as for generated drafts of one prompt, at matched pool size k.
import sys, json, csv, numpy as np, collections
REPO="/Users/spangher/Projects/stanford-research/norm-research"; HERE=REPO+"/methods/taste_decomposition/rung2/pools_ext"; sys.path.insert(0,HERE)
import sizes_readout_lib as L
import pandas as pd
rng=np.random.default_rng(5)
TAGS=tuple(L.TAGS)+tuple(f"ptx{i}" for i in range(1,40))+("ptx7h",)+tuple(f"cfs{i}" for i in range(1,9))
PRE=["llama1b_base","llama3b_base","llama8b_base","llama70b_base","qwen3b_base","qwen7b_base","qwen14b_base","qwen32b_base","qwen72b_base","qwen3_4b_base","qwen3_8b_base","qwen3_14b_base","gemma1b_pt","gemma4b_pt","gemma12b_pt","gemma27b_pt","olmo7b_base","olmo32b_base"]
POST=["llama1b","llama3b","llama8bi","llama70b","qwen3b","qwen7b","qwen14b","qwen32b","qwen72b","qwen3_4b","qwen3_8b","qwen3_14b","gemma1b","gemma4b","gemma12b","gemma27b","olmo7b_inst","olmo32b_inst"]
G={"pretrained (doc)":[m+"__doc" for m in PRE],"post-trained (doc)":[m+"__doc" for m in POST],"post-trained open (chat)":["llama8bi","qwen3b","qwen7b","qwen14b","qwen32b","gemma12b","llama70b","qwen72b","llama1b","llama3b","gemma4b","gemma27b"],"closed-weight (chat)":["haiku55","sonnet55","opus55","fable52","gptluna","codex","gptastra"]}
SPL={"reedsy_contest":("datasets/creative-writing/reedsy_prompts/dense_standard/split","id"),"so_accepted":("datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc/split","row_id"),"so_votes":("datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc/split","row_id")}
def grp(task):
    d,k=SPL[task]; df=pd.concat([pd.read_csv(f"{REPO}/{d}/{s}.csv",dtype=str,keep_default_na=False,usecols=[k,"group"]) for s in ("eval","test")]); return dict(zip(df[k],df["group"]))
def wslope(a,zd,groups):
    sx=sy=0.; n=0
    for q in groups:
        if len(q)<2: continue
        x=a[q]-a[q].mean(); y=zd[q]-zd[q].mean(); sx+=(x*x).sum(); sy+=(x*y).sum(); n+=1
    return sy/sx if sx>0 else np.nan, n
def pick(A,a,tau,zd,q): k=A[q]==A[q].max(); return tau[q][k].mean()-tau[q].mean(), a[q][k].mean()-a[q].mean(), (zd[q]<zd[q][np.argmax(A[q])]).mean()+.5*(zd[q]==zd[q][np.argmax(A[q])]).mean()
def pools(A,a,tau,zd,groups,k,draws=40):
    out=[]
    for q in groups:
        if len(q)<k: continue
        r=[pick(A,a,tau,zd,rng.choice(q,k,replace=False)) for _ in range(draws if len(q)>k else 1)]; out.append(np.mean(r,axis=0))
    return np.array(out)
def ci(v): b=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(1000)]; return np.percentile(b,2.5),np.percentile(b,97.5)
for task in SPL:
    d=L.load(task,tags=TAGS); a,zd,tau,A,pid,fam,real,ids=d["a"],d["zd"],d["tau"],d["A"],d["pid"],d["fam"],d["real"],d["ids"]
    g=grp(task); gr=np.array([g.get(i,"?") if r else "" for i,r in zip(ids,real)]); miss=(gr[real]=="?").sum()
    HG=[np.flatnonzero(real&(gr==u)) for u in np.unique(gr[real]) if u not in ("?","")]; sizes=[len(q) for q in HG]
    bw,ng=wslope(a,zd,HG); print("\n=== %s: %d human reference rows, %d groups (sizes: %s), %d unmatched | slope across human texts %.2f, within same group %.2f (%d groups with 2+)"%(task,real.sum(),len(HG),dict(sorted(collections.Counter(sizes).items())),miss,d["b"],bw,ng))
    for k in (2,3,4):
        H=pools(A,a,tau,zd,HG,k)
        if len(H)<15: continue
        lo,hi=ci(H[:,0]); line="  k=%d  human same group (n=%3d): pick tacit %+.2f [%+.2f,%+.2f], criteria gain %.2f, rate %+.2f, pct %.2f"%(k,len(H),H[:,0].mean(),lo,hi,H[:,1].mean(),H[:,0].mean()/H[:,1].mean(),H[:,2].mean()); print(line)
        for gname,S in G.items():
            m=np.isin(fam,S); P=[]
            for s in S:
                ms=fam==s
                if ms.sum()<80: continue
                P+= [np.flatnonzero(ms&(pid==u)) for u in np.unique(pid[ms])]
            P=[q for q in P if len(q)>=k]
            if len(P)<30: continue
            X=pools(A,a,tau,zd,P,k,draws=6); lo,hi=ci(X[:,0]); bwg,_=wslope(a,zd,P)
            print("       %-26s (n=%5d): pick tacit %+.2f [%+.2f,%+.2f], criteria gain %.2f, rate %+.2f, pct %.2f | within-prompt slope %.2f"%(gname,len(X),X[:,0].mean(),lo,hi,X[:,1].mean(),X[:,0].mean()/X[:,1].mean(),X[:,2].mean(),bwg))
