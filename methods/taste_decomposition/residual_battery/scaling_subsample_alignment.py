"""Recover frozen row positions when natural item IDs are not unique."""
import random
import numpy as np


def subsample_positions(ids,y,sub_ids,seed,n_max):
    ids=list(map(str,ids));wanted=list(map(str,sub_ids));y=np.asarray(y)
    if len(set(ids))==len(ids):
        pos={key:i for i,key in enumerate(ids)}
        indices=[pos[key] for key in wanted]
    else:
        # Exactly the pilot runner's prospective stratified sampling recipe.
        rng=random.Random(seed);n=min(n_max,len(ids))
        pos=np.flatnonzero(y==1).tolist();neg=np.flatnonzero(y==0).tolist()
        indices=sorted(rng.sample(pos,min(len(pos),n//2))+rng.sample(neg,min(len(neg),n-n//2)))
    if [ids[i] for i in indices]!=wanted:
        raise ValueError("Cannot reproduce frozen subsample row positions")
    return np.asarray(indices,dtype=int)
