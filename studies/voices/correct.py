"""Disconfirm a frontier model's forecast on 288 other people's anonymous writing."""
import json

import numpy as np
import pandas as pd

from brain.correction import Challenge
from brain.data import load
from brain.evaluate import interval,mse
from brain.model import solve
from brain.narrative import standardize
from studies.reversals.run import HERE as REV
from .run import HERE, project, match, centered, scores
from .correction_packets import remaining

BUDGETS = (4,8,16)


def inputs(p):
    df=pd.concat([pd.read_csv(HERE/f"holdout_{k}.csv",header=None,index_col=0) for k in range(6)])
    assert list(df.index)==[f"w{i:03}" for i in range(288)]
    text = df.to_numpy(float)
    assert text.shape==(288,28) and np.all((text>=1)&(text<=5))
    f = p.semantics()
    ref = p.people("fit")
    test = p.people("test")[remaining()]
    j = p.items.index.get_indexer(pd.read_csv(REV/"rank_coverage.csv").item)
    assert np.isin(j,p.columns("source")).all()
    items = np.flatnonzero(p.items.block=="values")[::2]
    source=np.r_[p.columns("source"),p.columns("dev")]
    assert not np.intersect1d(source,items).size
    proxy = project(p.answers[np.ix_(ref,source)],f.iloc[source],f.iloc[items])
    bank = Challenge(p.answers[np.ix_(ref,j)],proxy)
    src = p.columns("source")
    x = standardize(p.answers[np.ix_(np.r_[ref,test],src)],len(ref))
    # Reproduce the earlier frozen full model from its selected penalty.
    cfg = json.loads((HERE/"results.json").read_text())["development"]["full"]
    penalty = float(cfg["selected"])
    x /= np.sqrt(np.square(x[:len(ref)]).sum(1).mean())
    coeff = solve(x[:len(ref)].T@x[:len(ref)],x[:len(ref)].T@proxy,penalty)
    prior = f.prior.values[items]
    full = np.clip(prior+x[len(ref):]@coeff,1.,5.)
    return bank, text[:,:12], text[:,12:], p.answers[np.ix_(test,j)], prior, full, items


def run():
    p=load("twin")
    bank,base,expected,ratings,prior,full,target=inputs(p)
    n = len(base)
    generic = np.full((n,len(bank.x)),1./len(bank.x))
    start = bank.start(expected)
    take = lambda item: ratings[np.arange(n),item]
    shifts,path,ess=bank.replay(start,take,BUDGETS)
    fixed = np.broadcast_to(np.argsort(-bank.gain(generic[:1])[0]),ratings.shape)
    ctrl = bank.replay(start,take,BUDGETS,fixed)[0]
    uniform = bank.replay(generic,take,BUDGETS,path)[0]
    rnd = []
    for seed in range(16):
        seq = np.random.default_rng(1928+seed).permutation(16)
        rnd.append(bank.replay(start,take,BUDGETS,np.broadcast_to(seq,ratings.shape))[0])
    pred=dict(direct=base, full=full, prior=np.broadcast_to(prior,base.shape))
    for k in BUDGETS:
        pred[f"challenge{k}"]=np.clip(base+shifts[k],1,5)
        pred[f"fixed{k}"]=np.clip(base+ctrl[k],1,5)
        pred[f"generic{k}"]=np.clip(base+uniform[k],1,5)
        pred[f"questions_only{k}"]=np.clip(prior+uniform[k],1,5)
        # A simpler update on precisely the same observed errors.
        delta = []
        for z,order in enumerate(path[:,:k]):
            a = bank.x[:,order]
            b = solve(a.T@a/len(a), a.T@bank.y/len(a), .35)
            delta.append(((ratings[z,order]-expected[z,order])/bank.scale[order])@b)
        pred[f"linear{k}"] = np.clip(base+np.asarray(delta),1.,5.)
    # All predictions are frozen before reading either block of outcomes.
    ref,test = p.people("fit"),p.people("test")[remaining()]
    q = standardize(p.answers[np.ix_(np.r_[ref,test],p.columns("source"))],len(ref))
    swap,a,b,info=match(q[len(ref):])
    pred["blind_swap"]=base[swap]
    y = p.answers[np.ix_(test,target)]
    ref_mean = np.nanmean(p.answers[np.ix_(ref,target)],axis=0)
    out=scores(pred,y,ref_mean,a,b)
    out.update(matching=info,median_effective_n=ess,
               unique_paths={k:len(np.unique(path[:,:k],axis=0)) for k in BUDGETS},
               initial_median_effective_n=float(np.median(1./(start**2).sum(1))))
    loss=lambda yhat:np.nanmean(centered(y-yhat)**2,1)
    err = {name:loss(z) for name,z in pred.items()}
    out["comparisons"]={}
    for k in BUDGETS:
        name=f"challenge{k}"
        key=f"random{k}"
        err[key]=np.mean([loss(np.clip(base+z[k],1,5)) for z in rnd],axis=0)
        out["scores"][key]=dict(profile_mse=float(err[key].mean()))
        out["comparisons"][k]={control:interval(err[control]-err[name])
            for control in ("direct","full",key,f"generic{k}",f"linear{k}",f"fixed{k}")}
        delta=(err["direct"]-err[name])/err["direct"].mean()
        out["comparisons"][k]["relative_to_direct"]=interval(delta)
        print(k,out["comparisons"][k])
        # Number of actual reversals and their accuracy on non-ties.
        i,j=np.triu_indices(len(target),1)
        old=base[:,i]-base[:,j]
        new=pred[name][:,i]-pred[name][:,j]
        truth=y[:,i]-y[:,j]
        flips=(old*new<0)&(np.abs(new)>1e-10)&np.isfinite(truth)&(truth!=0)
        out["comparisons"][k]["reversals"]=dict(total=int(flips.sum()),
            corrected=int(((truth*new>0)&flips).sum()),participants=int(flips.any(1).sum()))
    (HERE/"correction.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print({k:round(v["profile_mse"],5) for k,v in out["scores"].items()})
    print(out["scores"]["direct"],ess,out["unique_paths"])


if __name__=="__main__":
    run()
