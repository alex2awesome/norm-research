"""Check whether the unchanged nested grouped recipe is estimable on E."""
import math
import numpy as np
from sklearn.model_selection import GroupKFold


def limitation(f):
    y,g=f["y"],f["groups"]
    if len(set(g))<3:return "Fewer than three groups: nested grouped selection is undefined."
    outer=GroupKFold(min(5,len(set(g)))).split(np.zeros(len(y)),y,g)
    for tr,_ in outer:
        inner=GroupKFold(min(3,len(set(g[tr])))).split(np.zeros(len(tr)),y[tr],g[tr])
        for itr,ite in inner:
            labels=y[tr][itr];counts=np.bincount(labels,minlength=2)
            if counts.min()<2 or math.ceil(.1*len(labels))<2 or len(set(y[tr][ite]))<2:
                return ("Frozen nested grouped HistGB recipe is not estimable: an inner training or validation "
                        f"fold cannot support two classes (training n={len(labels)}, class counts={counts.tolist()}). "
                        "No alternative folds, early-stopping rule, or hyperparameters substituted.")
    return None
