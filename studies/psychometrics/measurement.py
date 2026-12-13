"""Twin-2K-500. Can a better measurement policy transfer to other judgments?"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from brain.data import fetch, load
from brain.evaluate import draws, interval, mse
from brain.graded import Bank, GRID, curves
from brain.model import regression, solve
from brain.rank_design import coverage
from studies.reversals.links import assignment, estimates
from studies.reversals.run import HERE as LINKS, Repeated

HERE = Path(__file__).resolve().parent
BUDGETS = (4,8,16,25)
KEY = {
    "extraversion": (25, [1,-6,11,16,-21,26,-31,36]),
    "agreeableness": (25, [-2,7,-12,17,22,-27,32,-37,42]),
    "conscientiousness": (25, [3,-8,13,-18,-23,28,33,38,-43]),
    "neuroticism": (25, [4,-9,14,19,-24,29,-34,39]),
    "openness": (25, [5,10,15,20,25,30,-35,40,-41,44]),
    "green": (235, [1,2,3,4,5,6]),
    "self_concept_clarity": (237, [-1,-2,-3,-4,-5,6,-7,-8,-9,-10,11,-12]),
    "maximizing": (239, [1,2,3,4,5,6]),
}


def keys(names):
    key = {}
    for k,(block,items) in enumerate(KEY.values()):
        for i in items:
            key[f"QID{block}_{abs(i)}"] = (k, np.sign(i))
    if len(names)!=len(key) or set(names)!=set(key):
        raise ValueError("Source bank changed")
    return np.array([key[name] for name in names]).T


class Transfer:
    """The previous relationship model. Only the intermediate anchors are new."""
    def __init__(self,p, names, anchors, ratings):
        work = pd.read_csv(LINKS/"work_features.csv",index_col="item").prior
        policy = p.semantics().loc[p.items.block=="policy"].prior
        self.work = work.index
        self.prior = np.r_[policy.values,work.values]
        links = np.column_stack([estimates(k,names[anchors],target).mean(0)
                                 for k,target in [("links",policy.index),("work",work.index)]])
        self.mu = ratings.mean(0)
        sd = ratings.std(0)
        z = (ratings-self.mu)/sd
        self.coeff = solve(z.T @ z/len(z),links,.35)/sd[:,None]

    def functions(self, model, anchors):
        # Remove all common offsets within policy and within work separately.
        # The variance trace then equals pairwise contrast risk up to a constant.
        weights = np.zeros((len(model.dimension),20))
        for sl in (slice(10),slice(10,20)):
            w = self.coeff[:,sl]
            weights[anchors,sl] = w - w.mean(1,keepdims=True)
        return model.project(weights)

    def forecast(self, predicted):
        return np.clip(self.prior+(predicted-self.mu)@self.coeff,1,5)


def replay(model, responses, eligible, budgets=BUDGETS, plans=None, functions=None):
    """Only selected responses are read. A plan is one order per person."""
    n = len(responses)
    if max(budgets)>eligible.sum():
        raise ValueError("Budget exceeds number of eligible questions")
    available = np.broadcast_to(eligible,(n,len(eligible))).copy()
    posterior = model.start(n)
    row = np.arange(n)
    order = np.empty((n,max(budgets)),int)
    visible = np.zeros_like(responses)
    for i in range(max(budgets)):
        chosen = model.next(posterior,available,functions) if plans is None else plans[:,i]
        if not available[row,chosen].all():
            raise ValueError("Ineligible or repeated item")
        actual = responses[row,chosen]
        model.update(posterior,chosen,actual)
        visible[row,chosen] = actual
        order[:,i] = chosen
        available[row,chosen] = False
        if i+1 in budgets:
            yield order[:,:i+1].copy(),visible.copy(),posterior.copy()


def readouts(model, visible, posterior, ref_mean):
    """Matching subsets only. Missing-by-design item means are zero residuals."""
    selected = visible!=0
    raw = np.where(selected, visible-ref_mean,0.)
    grouping = np.eye(len(KEY))[model.dimension]
    sums = (np.where(selected,visible-3,0.)*model.orientation) @ grouping
    cnt = selected @ grouping
    theta = posterior @ GRID
    number = selected.sum(1)
    style = np.c_[visible.sum(1)/number,
                  np.where(selected, np.abs(visible-3),0.).sum(1)/number]
    return {"keyed":sums/cnt.clip(1), "theta":theta,
            "theta_style":np.c_[theta,style], "raw":np.c_[raw,selected]}


def ridge(x, reference):
    """The input stacks reference first, then test. Only the first rows fit."""
    n = len(reference)
    mu = reference.mean(0)
    z = (x-x[:n].mean(0))/x[:n].std(0).clip(.1)
    return np.clip(mu+regression(z[:n],reference-mu,z[n:],.1),1,5)


def diagnostic(model, names, fit, dev):
    """Select the strongest adjusted Q3 in calibration, check it in development."""
    def residuals(a):
        post = model.start(len(a))
        for i in range(a.shape[1]):
            model.update(post,np.full(len(a),i),a[:,i])
        return (a-model.predict(post,np.arange(a.shape[1])))*model.orientation

    def q3(resid, weights):
        means = weights @ resid
        cross = (weights @ (resid[:,:,None]*resid[:,None,:]).reshape(len(resid),-1))
        cov = cross.reshape(-1,len(col),len(col)) - means[:,:,None]*means[:,None,:]
        sd = np.sqrt(np.diagonal(cov,axis1=1,axis2=2).clip(1e-12))
        r = (cov/(sd[:,:,None]*sd[:,None,:]))[:,a,b]
        return r-r.mean(1,keepdims=True)

    r,s = residuals(fit),residuals(dev)
    result = {}
    for k,label in enumerate(KEY):
        col = np.flatnonzero(model.dimension==k)
        a,b = np.triu_indices(len(col),1)
        keyed = fit[:,col]*model.orientation[col]
        alpha = len(col)/(len(col)-1)*(1-keyed.var(0).sum()/keyed.sum(1).var())
        coef = q3(r[:,col],np.full((1,len(fit)),1/len(fit)))[0]
        choice = coef.argmax()
        checked = q3(s[:,col],np.vstack([np.full(len(dev),1/len(dev)),draws(len(dev))]))[:,choice]
        result[label] = dict(alpha=float(alpha), pair=names[col[[a[choice],b[choice]]]].tolist(),
                             adjusted_q3=float(coef[choice]),development_q3=float(checked[0]),
                             dev_ci=np.quantile(checked[1:],[.025,.975]).tolist())
    return result


def predict_all(p):
    src = p.columns("source")
    names = p.items.index[src]
    train,dev,test = [p.answers[np.ix_(p.people(k),src)] for k in ("fit","dev","test")]
    anchors = coverage(train,16)
    eligible = np.ones(len(src),bool)
    eligible[anchors] = False
    bank = Bank.fit(train,*keys(names))
    transport = Transfer(p,names,anchors,train[:,anchors])
    transform = transport.functions(bank,anchors)
    # Remove all evaluation anchor answers, even from in-memory replay matrices.
    pool = np.vstack([train,test])
    pool[:,anchors] = np.nan
    dev_pool = dev.copy()
    dev_pool[:,anchors] = np.nan
    diagnostics = diagnostic(bank,names,train,dev)
    _,_,slopes,cuts = curves(bank.params)
    out = dict(fit=len(train),development=len(dev),test=len(test),anchors=names[anchors].tolist(),
               diagnostics=diagnostics,item_parameters={k:[float(a),*b.tolist()]
                     for k,a,b in zip(names,slopes[:,0],cuts,strict=True)},interviews={})
    donor,_,_ = next(replay(bank,dev_pool,eligible,(max(BUDGETS),)))
    fixed = bank.fixed(eligible,max(BUDGETS))
    plans = {"traits":None, "targets":None, "fixed":np.tile(fixed,(len(pool),1)),
             "yoked":donor[np.arange(len(pool))%len(donor)]}
    out["fixed_order"] = names[fixed].tolist()
    forecasts, distributions = {}, {}
    for method, schedule in plans.items():
        print("Replaying", method, flush=True)
        forecasts[method] = {}
        out["interviews"][method] = {}
        for order,visible,post in replay(bank,pool,eligible,plans=schedule,
                                        functions=transform if method=="targets" else None):
            k = order.shape[1]
            views = readouts(bank,visible,post,train.mean(0))
            pred = {name:ridge(x,train[:,anchors]) for name,x in views.items()}
            pred["graded"] = bank.predict(post[len(train):],anchors)
            forecasts[method][k] = pred
            distributions[method,k] = np.einsum("nig,igc->nic",
                post[len(train):,bank.dimension[anchors]], bank.prob[anchors])
            path = order[len(train):]
            variance = post[len(train):] @ (GRID**2) - (post[len(train):] @ GRID)**2
            out["interviews"][method][k] = dict(unique_paths=len(np.unique(path,axis=0)),
                mean_posterior_variance=float(variance.mean()),
                prompt_counts=dict(zip(KEY,(np.bincount(bank.dimension[path].ravel(),
                                               minlength=len(KEY))/len(path)).tolist())))
    empirical = np.mean(train[:,anchors,None] == np.arange(1,6),axis=0)
    return out,transport,forecasts,distributions,empirical


def evaluate(p, out, transport, forecasts, distributions, empirical):
    """The only access to target answers and test participants' anchor labels."""
    hold = p.people("test")
    a,b = np.triu_indices(10,1)
    anchors = p.answers[np.ix_(hold,p.items.index.get_indexer(out["anchors"]))]
    policy = p.answers[np.ix_(hold,np.flatnonzero(p.items.block=="policy"))]
    work = pd.read_csv(fetch("twin.csv"),usecols=transport.work.tolist())[transport.work].to_numpy()
    work = 1+(work[hold]-1.)*4/6
    repeated = Repeated(p).stable
    strict = np.nan_to_num(np.sign(work[:,a]-work[:,b]))
    def metrics(pred):
        y = transport.forecast(pred)
        return dict(anchor_mse=mse(anchors,pred),policy_mse=mse(policy,y[:,:10]),
                    work_mse=mse(work,y[:,10:]),
                    policy_assignment=assignment(repeated,y[:,a]-y[:,b]),
                    work_assignment=assignment(strict,y[:,10+a]-y[:,10+b]))
    def means(d):
        return {k:float(v.mean()) for k,v in d.items()}
    out["zero_history"] = means(metrics(np.broadcast_to(transport.mu,anchors.shape)))
    out["observed_anchors"] = means(metrics(anchors))
    # Secondary check added after viewing the primary point-prediction results.
    def rps(pr):
        cdf = np.cumsum(pr,axis=-1)[...,:4]
        return np.mean((cdf-(anchors[:,:,None]<=np.arange(1,5)))**2,axis=(1,2))
    pooled = rps(empirical)
    out["empirical_anchor_rps"] = float(pooled.mean())
    by_method = {}
    for method,curve in forecasts.items():
        for budget,models in curve.items():
            scores = {name:metrics(pred) for name,pred in models.items()}
            out["interviews"][method][budget]["scores"] = {name:means(s) for name,s in scores.items()}
            probabilities = distributions[method,budget]
            np.testing.assert_allclose(probabilities @ np.arange(1,6),models["graded"])
            loss = rps(probabilities)
            out["interviews"][method][budget]["anchor_distribution"] = dict(
                rps=float(loss.mean()),gain_over_pooled=interval(pooled-loss))
            if budget==16:
                by_method[method] = scores
    out["paired_gains_at_16"] = {}
    def contrast(label, x, y):
        out["paired_gains_at_16"][label] = {key:interval(y[key]-x[key] if key.endswith("mse")
                                                            else x[key]-y[key]) for key in x}
    for name in by_method["traits"]:
        for first,second in (("traits","yoked"),("traits","fixed"),("targets","traits")):
            contrast(f"{name}_{first}_vs_{second}",by_method[first][name],by_method[second][name])
    for method,models in by_method.items():
        for key in ("raw","keyed","theta","theta_style"):
            contrast(f"{method}_graded_vs_{key}",models["graded"],models[key])
    return out


if __name__=="__main__":
    p = load("twin")
    result = evaluate(p,*predict_all(p))
    (HERE/"measurement.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for key,curve in result["interviews"].items():
        print(key,curve[16]["scores"]["graded"])
