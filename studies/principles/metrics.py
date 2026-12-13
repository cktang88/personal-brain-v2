"""Equally weighted people, with resampling of their disjoint pairs."""
import numpy as np
from brain.principles import center


def one(y, p):
    i,j = np.triu_indices(len(y), 1)
    d = np.sign(y[i]-y[j])
    t = np.sign(p[i]-p[j])
    rank = np.mean(.5+.5*d[d!=0]*t[d!=0]) if d.any() else np.nan
    top = (y[np.isclose(p,p.max(),rtol=0,atol=1e-10)]==y.max()).mean() if d.any() else np.nan
    return np.mean((center(y)-center(p))**2), rank, top


def bootstrap(v, pairs):
    """Recompute the person-weighted mean on each draw, preserving missingness."""
    v = np.asarray(v)
    if not np.isfinite(v).any():
        return None
    good = np.isfinite(v[pairs]).any(axis=1)
    blocks = v[pairs][good]
    n = len(blocks)
    idx = np.random.default_rng(1625).integers(n, size=(10000,n))
    sums = np.nansum(blocks,axis=1)
    counts = np.isfinite(blocks).sum(axis=1)
    draws = sums[idx].sum(1) / counts[idx].sum(1)
    return [float(np.nanmean(v)), *np.quantile(draws,[.025,.975]).tolist()]


def report(labels, assessments, predictions, partners):
    pairs = np.array([(i,j) for i,j in enumerate(partners) if i < j])
    assert np.array_equal(np.sort(pairs.ravel()),np.arange(len(labels)))
    per = {key:np.asarray([one(y,p) for y,p in zip(labels,vals,strict=True)])
           for key,vals in predictions.items()}
    table = {k:dict(zip(("mse","order","top"),np.nanmean(v,axis=0).tolist())) for k,v in per.items()}
    comparisons = {}
    for main in ("contrast","behavior","rich_blend"):
        if main not in per:
            continue
        comparisons[main] = {key:bootstrap(v[:,0]-per[main][:,0],pairs)
                             for key,v in per.items() if key!=main}
    mutually_exclusive = []
    n_opposite = n_eligible = n_decisive = vote = 0
    for y,x in zip(labels, assessments, strict=True):
        i,j = x.conflict()
        n_opposite += len(i)
        n_eligible += len(y)*(len(y)-1)//2
        v = np.sign((y[i]-y[j])*(x.own[i]-x.own[j]))
        agrees = v[v!=0] > 0
        n_decisive += len(agrees)
        vote += int(agrees.sum())
        mutually_exclusive.append(agrees.mean() if len(agrees) else np.nan)
    mask = np.isfinite(mutually_exclusive)
    conflicts = dict(total_comparisons=n_eligible, opposite_rules=n_opposite, decisive=n_decisive,
                     wins=vote,people=int(mask.sum()), clusters=int(mask[pairs].any(1).sum()),
                     individual_accuracy=bootstrap(mutually_exclusive,pairs))
    return dict(people=len(labels),answers=sum(map(len,labels)),pairs=len(pairs),
                strict_people=int(np.isfinite(per["contrast"][:,1]).sum()),metrics=table,
                comparison_mse_reduction=comparisons,opposed=conflicts)
