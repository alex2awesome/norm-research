"""Within-context sensitivity for cells carrying a pooled-mixture caveat."""
import numpy as np
from sklearn.metrics import roc_auc_score


def summarize(y,groups,predictions,n_boot=2000):
    rows=[]
    for group in np.unique(groups):
        ix=np.flatnonzero(groups==group)
        if len(np.unique(y[ix]))<2:continue
        auc={key:float(roc_auc_score(y[ix],value[ix])) for key,value in predictions.items()}
        record=auc["record_VAT"]-auc["record_VA"]
        rows.append(dict(group=str(group),n=len(ix),AUC=auc,gap_record=record,
                         delta_C1=record-(auc["sampled_VAT"]-auc["sampled_VA"]),
                         gain_F=auc["fused_VA"]-auc["record_VA"],
                         residual_C1_F=auc["combined_VAT"]-auc["combined_VA"]))
    if not rows:return dict(status="no mixed-label contexts",groups=[])
    rng=np.random.default_rng(0);indices=rng.integers(0,len(rows),size=(n_boot,len(rows)))
    macro={}
    for key in ("gap_record","delta_C1","gain_F","residual_C1_F"):
        values=np.array([r[key] for r in rows]);boot=values[indices].mean(axis=1)
        macro[key]=dict(estimate=float(values.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist())
    return dict(protocol="Seed-0 grouped OOF; equal-weight mean of within-context AUC contrasts; paired bootstrap resamples contexts. Descriptive per-context values have no fabricated single-context cluster interval.",
                n_mixed_contexts=len(rows),n_all_contexts=len(np.unique(groups)),macro=macro,groups=rows,
                small_context_count_warning=len(rows)<10)
