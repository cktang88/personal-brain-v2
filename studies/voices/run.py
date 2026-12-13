"""Test unseen-topic forecasts from three first-person descriptions."""
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from brain.data import fetch, load
from brain.model import center,solve
from brain.evaluate import interval, mse
from brain.neural import encode_items
from brain.narrative import train, Search, standardize
from brain.rank_design import coverage
from studies.reversals.direct import cohort
from studies.reversals.run import HERE as REV
from .encode import HERE, texts, representations


def style(rows):
    values = [[len(t),len(t.split()),len(set(t.lower().split()))/max(1,len(t.split())),
               sum(t.count(m) for m in '.,:?!'),len(t)/max(1,len(t.split()))]
              for t in rows.ravel()]
    return np.asarray(values).reshape(len(rows),-1)


def project(labels,src,dest):
    a,b = [encode_items(f.drop(columns="prior").to_numpy(float)) for f in (src,dest)]
    _,y = center(labels)
    return y @ solve(a@a.T,a@b.T,2.)


def match(x):
    """Disjoint nearest available records under a fixed random visit order."""
    d = cdist(x,x)/np.sqrt(x.shape[1])
    np.fill_diagonal(d,np.inf)
    unused = np.ones(len(x),bool)
    pairs = []
    for i in np.random.default_rng(1215).permutation(len(x)):
        if unused[i]:
            j = int(np.argmin(np.where(unused,d[i],np.inf)))
            assert j != i
            pairs.append((i,j))
            unused[[i,j]]=False
    a,b = np.array(pairs).T
    g = np.arange(len(x))
    g[a],g[b] = b,a
    return g,a,b,dict(n=len(a),median_matched=float(np.median(d[a,b])),
                       median_any=float(np.median(d[np.triu_indices(len(x),1)])),
                       median_max_gap=float(np.median(np.max(abs(x[a]-x[b]),axis=1))))


def centered(x):
    return x-np.nanmean(x,axis=1,keepdims=True)


def scores(pred,y,ref,a,b):
    within = {k:np.nanmean(centered(y-z)**2,1) for k,z in pred.items()}
    result={}
    i,j = np.triu_indices(y.shape[1],1)
    diff = y[:,i]-y[:,j]
    dissent = diff*(ref[i]-ref[j])<0
    for key,z in pred.items():
        u,v=centered(y),centered(np.where(np.isfinite(y),z,np.nan))
        cov = np.nanmean((u-np.nanmean(u,0))*(v-np.nanmean(v,0)))
        order = np.sign(np.round(z[:,i]-z[:,j],10))
        credit = .5+.5*np.sign(diff)*order
        line = dict(profile_mse=float(within[key].mean()),mse=float(mse(y,z).mean()),
                    profile_covariance=float(cov),dissent_recall=float(credit[dissent].mean()),
                    strict_order=float(credit[(diff!=0)&np.isfinite(diff)].mean()))
        if a is not None:
            dot = np.nansum(centered(y[a]-y[b])*(z[a]-z[b]),axis=1)
            line["assignment"] = interval((dot>1e-9)+.5*(abs(dot)<=1e-9))
        result[key] = line
    comparisons = {}
    for key,base in [("context","full"),("roles","pooled"),("plus_context","full"),
                     ("plus_context","additive"),("plus_context","plus_pooled"),
                     ("plus_context","swapped"),("direct","full"),("direct","context"),
                     ("direct","direct16"),("direct","blind_swap")]:
        if key in within and base in within:
            diff = within[base]-within[key]
            if base in ("swapped","blind_swap"):
                diff = (diff[a]+diff[b])/2
            comparisons[key+"_over_"+base]=interval(diff)
    return dict(people=len(y),dissent=int(dissent.sum()),scores=result,gains=comparisons)


def build(p,e,styles):
    fit,dev,test = (p.people(k) for k in ("fit","dev","test"))
    ids = np.r_[fit,dev,test]
    s,d = p.columns("source"),p.columns("dev")
    inp = p.answers[np.ix_(ids,s)]
    j=coverage(inp[:len(fit)],16)
    features=p.semantics()
    tuning = Search(p.answers[np.ix_(dev,d)],features.prior.values[d],
                    p.items.block.values[d], project(inp[:len(fit)],features.iloc[s],features.iloc[d]))
    f = train(inp,e[ids],styles[ids],j,len(fit),tuning)
    # No target responses from anyone up to and including the cold forecasts.
    work = pd.read_csv(REV/"work_features.csv",index_col="item")
    values = features.loc[p.items.block=="values"].iloc[::2]
    targets=pd.concat([work,values])
    known = np.r_[s,d]
    proxy = project(p.answers[np.ix_(fit,known)], features.iloc[known],targets)
    x = standardize(inp,len(fit))[-len(test):]
    swap,a,b,info = match(x)
    def forecast(z,prior):
        predictions = {k:w.apply(z,prior) for k,w in f.items()}
        predictions["prior"]=np.broadcast_to(prior,predictions["full"].shape)
        delta = (f["plus_context"].target-f["full"].target)@z
        predictions["swapped"]=np.clip(prior+f["full"].target@z+delta[swap],1,5)
        return predictions
    return forecast(proxy,targets.prior.values), forecast, (a,b,info,x), tuning.records


def direct_scores(cold,truth,reference,x):
    ids=cohort()
    df=pd.concat([pd.read_csv(HERE/f"direct_{k}.csv",header=None,index_col=0) for k in range(4)])
    assert list(df.index)==[f"n{i:03}" for i in range(len(ids))]
    direct=df.to_numpy(float)
    assert direct.shape==(170,22) and np.all((direct>=1)&(direct<=5))
    short=pd.concat([pd.read_csv(REV/f"forecast_{k}.csv",header=None,index_col=0) for k in range(4)])
    assert list(short.index)==[f"z{i:03}" for i in range(len(ids))]
    swap,a,b,info=match(x[ids])
    out={}
    for block,j in (("work",slice(10)),("values",slice(10,None))):
        pred={k:v[ids,j] for k,v in cold.items() if k!="swapped"}
        pred.update(direct=direct[:,j],blind_swap=direct[swap,j])
        if block=="work":
            pred["direct16"]=short.to_numpy(float)[:,10:]
        out[block]=scores(pred,truth[ids,j],reference[j],a,b)
    out["matching"]=info
    return out


def main():
    p=load("twin")
    fit,test=p.people("fit"),p.people("test")
    text=texts()
    cold,forecast,(a,b,info,x),settings=build(p,representations(),style(text))
    # The following target reads are only for scoring or the separate upper comparator.
    names=pd.read_csv(REV/"work.csv").item
    work=pd.read_csv(fetch("twin.csv"),usecols=["pid",*names])
    assert work.pid.is_unique and work.pid.equals(pd.read_csv(fetch("twin.csv"),usecols=["pid"]).pid)
    values=p.answers[:,p.items.block=="values"][:,::2]
    y=np.c_[1.+(work[names].to_numpy(float)-1.)*4/6,values]
    assert np.isfinite(y[:,:10]).sum(1).min()>=8 and np.isfinite(values).sum(1).min()>=6
    mu,z=center(y[fit])
    supervised=forecast(z,mu)
    out=dict(matching=info,development=settings,
             words=np.percentile([sum(len(t.split()) for t in row) for row in text[test]],
                                  [10,50,90]).tolist())
    for regime,forecasts in [("unseen",cold),("supervised",supervised)]:
        out[regime]={block:scores({k:v[:,j] for k,v in forecasts.items()},
                                  y[test,j],mu[j],a,b)
                     for block,j in [("work",slice(10)),("values",slice(10,None))]}
    out["direct"]=direct_scores(cold,y[test],mu,x)
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(info,out["words"])
    print({k:v["selected"] for k,v in settings.items()})
    for regime in ("unseen","supervised","direct"):
        for block in ("work","values"):
            r=out[regime][block]
            print(regime,block,{k:round(v["profile_mse"],5) for k,v in r["scores"].items()})
            print({k:[round(x,5) for x in v.values()] for k,v in r["gains"].items()})


if __name__=="__main__":
    main()
