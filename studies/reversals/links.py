"""Do explicit pairwise semantic predictions supply useful missing links?"""
import json
import numpy as np
import pandas as pd

from brain.data import load, fetch
from brain.evaluate import interval, mse
from brain.model import regression, solve
from brain.neural import encode_items
from brain.rank_design import coverage
from .run import HERE, Replay, Repeated, auc_influence


def estimates(label, inputs, targets):
    out = []
    for k in "abc":
        table = pd.read_csv(HERE/f"{label}_{k}.csv",index_col="item")
        assert list(inputs)==list(table.index) and list(targets)==list(table.columns)
        assert np.all(np.abs(table.values)<=.55)
        out.append(table.to_numpy(float))
    return np.stack(out)


def maps(x,q,links):
    r = links.mean(0)
    cov = x.T @ x / len(x)
    return dict(direct=q @ r, conditioned=q @ solve(cov,r,.35),
                penalized=q @ solve(cov @ cov,cov @ r,.35))


def transfer(p,m,j,features,links):
    # No answer to a target appears here, even for a calibration person.
    x,q = m.x[:,j], m.query[:,j]
    base = features.prior.to_numpy()
    phi = encode_items(features.drop(columns="prior").values.astype(float))
    use = np.setdiff1d(np.arange(len(m.other)),j)
    a = m.z[m.other[use]]
    w = solve(a @ a.T,a @ phi.T,2.)
    delta = regression(x,m.y[:,use]@w,q,.35)
    out = dict(fixed=delta,prior=np.zeros_like(delta))
    out.update(maps(x,q,links))
    for n,l in enumerate(links):
        out[f"annotator_{n+1}"] = q @ l
    for col in range(len(j)):
        ids = np.arange(len(j))!=col
        out["without_"+p.items.index[m.source[j[col]]]] = maps(
            x[:,ids],q[:,ids],links[:,ids])["conditioned"]
    return {k:np.clip(base+z,1,5) for k,z in out.items()}


def assignment(stable,delta):
    y = [auc_influence(x,r>0,r<0) for x,r in zip(delta.T,stable.T,strict=True)]
    return np.mean([v+inf for v,inf in y],axis=0)


def run(p,m,j,label):
    inputs = p.items.index[m.source[j]]
    features = p.semantics().loc[p.items.block=="policy"] if label=="links" else pd.read_csv(
        HERE/"work_features.csv",index_col="item")
    assert list(features.columns)==list(p.semantics().columns)
    links = estimates(label,inputs,features.index)
    forecasts = transfer(p,m,j,features,links)
    if label=="links":
        rep = Repeated(p)
        early = p.answers[:,m.t[rep.cols]]
        stable = rep.stable
    else:
        early = pd.read_csv(fetch("twin.csv"),usecols=list(features.index))[features.index].to_numpy(float)
        early = 1.+(early-1.)*4/6
    y = early[p.people("test")]
    # This benchmark has the same input history plus other people's target labels.
    forecasts["privileged"] = m.privileged(j,early[p.people("fit")])
    a,b = np.triu_indices(len(features),1)
    if label!="links":
        stable = np.nan_to_num(np.sign(y[:,a]-y[:,b]))
    results, scores = {}, {}
    for key,z in forecasts.items():
        order = z[:,a]-z[:,b]
        score = assignment(stable,order)
        signed = .5+.5*stable*np.sign(order)
        results[key]=dict(assignment=float(score.mean()),order=float(signed[stable!=0].mean()),
                          early_mse=float(mse(y,z).mean()))
        if label=="links":
            results[key]["outside_environment"]=float(assignment(stable[:,a>=3],order[:,a>=3]).mean())
            results[key]["dissent_recall"]=float(signed[rep.dissent].mean())
        scores[key] = score
    comparisons = {k:{other:interval(scores[k]-scores[other])
                      for other in ["fixed","direct","conditioned","privileged"]}
                   for k in ["direct","conditioned","penalized"]}
    return dict(people=len(y), comparisons=int(np.count_nonzero(stable)),scores=results,
                assignment_gain=comparisons)


def replay(save=False):
    from brain.relations import Interview
    p = load("twin")
    m = Replay(p)
    j = coverage(m.reference,16)
    result = {label:run(p,m,j,label) for label in ("links","work")}
    if save:
        interview = Interview.fit(p.items.index[m.source[j]],m.reference[:,j])
        interview.save(HERE/"interview.npz")
        (HERE/"links.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for label,report in result.items():
        print(label,report["comparisons"])
        for name,row in report["scores"].items():
            if not name.startswith("without") or "235" in name:
                print(name,{k:round(v,4) for k,v in row.items()})
        print(report["assignment_gain"]["conditioned"])


if __name__=="__main__":
    replay(save=True)
