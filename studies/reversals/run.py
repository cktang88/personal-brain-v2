"""Test whether an interview preserves the direction of repeated disagreements."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from brain.data import load, fetch
from brain.design import probes
from brain.evaluate import interval, selected, mse
from brain.model import center, fit, regression, solve
from brain.neural import encode_items
from brain.rank_design import coverage
from brain.select import configuration
from studies.frontier.panel import fetch as fetch_wave
from studies.discovery.run import predict as predict_dynamic, HERE as DISCOVERY

HERE = Path(__file__).resolve().parent
BUDGET = (4,8,16,25,32)


def orders(p, bank):
    src = p.columns("source")
    cfg = configuration(p.name,False)
    plan = selected(fit(p,p.columns("dev"),False),cfg)
    result = dict(development=[probes(plan,cfg["design"],32)],
                  raw_coverage=[coverage(bank,32,False)],
                  rank_coverage=[coverage(bank,32)])
    groups = p.items.block.values[src]
    rand, balanced = [], []
    for seed in range(16):
        rng = np.random.default_rng(seed+6111)
        rand.append(rng.permutation(len(src))[:32])
        queues = [list(rng.permutation(np.where(groups==g)[0])) for g in np.unique(groups)]
        seq = []
        while len(seq)<32:
            for k in rng.permutation(len(queues)):
                if queues[k]:
                    seq.append(queues[k].pop())
        balanced.append(np.array(seq[:32]))
    result.update(random=rand, balanced=balanced)
    return result


class Replay:
    """Planner and semantic model have no access to the future label bank."""
    def __init__(self,p):
        self.source = s = p.columns("source")
        d, self.t = p.columns("dev"), p.columns("test")
        ref, test = p.people("fit"), p.people("test")
        self.history = p.answers[np.ix_(test,s)]
        self.reference = bank = p.answers[np.ix_(ref,s)]
        self.mu,x = center(bank)
        self.sd = x.std(0).clip(.01)
        self.x = x / self.sd
        self.query = np.nan_to_num(self.history - self.mu) / self.sd
        self.other = np.r_[s,d]
        _,self.y = center(p.answers[np.ix_(ref,self.other)])
        f = p.semantics()
        self.z = encode_items(f.drop(columns="prior").values.astype(float))
        self.base = f.prior.values[self.t]

    def forecast(self, j, keep):
        use = np.arange(len(self.other))
        if not keep:
            use = np.setdiff1d(use,j)
        a,b = self.z[self.other[use]],self.z[self.t]
        w = solve(a @ a.T, a @ b.T, 2.)
        return np.clip(self.base+regression(self.x[:,j],self.y[:,use]@w,self.query[:,j],.35),1,5)

    def privileged(self, j, calibration):
        # Policy labels from the separate reference population.
        prior,y = center(calibration)
        return np.clip(prior + regression(self.x[:,j], y, self.query[:,j], .35),1,5)


def auc_influence(scores, positive, negative):
    """AUC and first order paired participant effects. Ties receive half credit."""
    n, p, q = len(scores), positive.sum(), negative.sum()
    if min(p,q) < 1:
        raise ValueError("Repeated orders must exist on both sides")
    scores = np.round(scores,12)  # e.g. integer tenths can have identical gaps
    a,b = scores[positive],scores[negative]
    r = rankdata(np.r_[a,b])
    win = (r[:p] - rankdata(a)) / q
    lose = 1. - (r[p:] - rankdata(b)) / p
    value = win.mean()
    inf = np.zeros(n)
    inf[positive] = n/p*(win-value)
    inf[negative] = n/q*(lose-value)
    return value,inf


class Repeated:
    def __init__(self,p):
        policy = p.items.index[p.items.block=="policy"]
        self.cols = np.flatnonzero(p.items.block.values[p.columns("test")]=="policy")
        assert list(policy[:3]) == ["QID287_1","QID287_2","QID287_3"]
        assert np.array_equal(policy,p.items.index[p.columns("test")[self.cols]])
        ids = pd.read_csv(fetch("twin.csv"),usecols=["pid"]).pid.to_numpy()
        b = pd.read_csv(fetch_wave("wave4_response.csv"),usecols=["pid",*policy]).set_index("pid")
        assert b.index.is_unique and set(b.index)==set(ids)
        a = p.answers[:,p.columns("test")[self.cols]]
        self.calibration = a[p.people("fit")]
        self.i,self.j = np.triu_indices(len(policy),1)
        idx = p.people("test")
        first, later = self.diff(a[idx]), self.diff(b.loc[ids[idx],policy].to_numpy())
        self.stable = (first*later>0)*np.sign(first)
        mean = self.diff(self.calibration).mean(0)
        self.dissent = self.stable*mean<0
        self.names = policy.to_numpy()

    def diff(self,x):
        return x[:,self.i] - x[:,self.j]

    def score(self, pred):
        d = np.round(self.diff(pred),12)
        results = [auc_influence(x,y>0,y<0) for x,y in zip(d.T,self.stable.T,strict=True)]
        # Per-person contributions have mean equal to the point estimate.
        u = np.array([v+inf for v,inf in results])
        credit = (np.sign(d)*self.stable+1.)/2
        valid = self.stable!=0
        return np.stack([u.mean(0),u[self.i>=3].mean(0),
                         (credit*self.dissent).mean(1)/self.dissent.mean(),
                         (credit*valid).mean(1)/valid.mean(),
                         (credit*(valid&~self.dissent)).mean(1)/(valid&~self.dissent).mean()])


def study(p):
    model = Replay(p)
    plans = orders(p,model.reference)
    truth = p.answers[np.ix_(p.people("test"),model.t)]
    repeated = Repeated(p) if p.name=="twin" else None
    report = dict(people=len(truth), prompts={}, curves={})
    for key, seq in plans.items():
        if len(seq)==1:
            report["prompts"][key] = p.items.index[model.source[seq[0]]].tolist()
    if repeated is not None:
        report.update(stable=int(np.count_nonzero(repeated.stable)),dissent=int(repeated.dissent.sum()),
                      total=int(repeated.stable.size),participants=int((repeated.stable!=0).any(1).sum()))
    for k in BUDGET:
        out = {}
        for name,seq in plans.items():
            for retain in (False, True):
                metrics = []
                for order in seq:
                    j = order[:k]
                    prediction = model.forecast(j,retain)
                    err = mse(truth,prediction)
                    row = err[None]
                    if repeated:
                        pred = prediction[:,repeated.cols]
                        row = np.vstack([err, repeated.score(pred)])
                    metrics.append(row)
                out[name+("_keep" if retain else "")] = np.mean(metrics,axis=0)
        if k==16:
            with np.load(DISCOVERY/f"{p.name}_model.npz") as archive:
                assert np.array_equal(archive["indices"],model.source[plans["development"][0][:k]])
                dyn = predict_dynamic(archive,model.history[:,plans["development"][0][:k]],model.t)
            err = mse(truth,dyn)
            out["dynamic"] = np.vstack([err,repeated.score(dyn[:,repeated.cols])]) if repeated else err[None]
        names = ["mse"]
        if repeated:
            names += ["assignment","outside_environment","dissent_recall","order","majority_recall"]
            for label in ("development","raw_coverage","rank_coverage"):
                pred = model.privileged(plans[label][0][:k],repeated.calibration)
                out[label+"_privileged"] = np.vstack([np.full(len(pred),np.nan),repeated.score(pred)])
        scores = {label:{m:float(row.mean()) for m,row in zip(names,data) if np.isfinite(row).all()}
                  for label,data in out.items()}
        detail = {}
        if k==16:
            for key,data in out.items():
                detail[key] = {m:interval((a-b) if m=="mse" else (b-a))
                               for m,a,b in zip(names,data,out["rank_coverage"])
                               if np.isfinite(a).all() and m in ("mse","assignment","outside_environment")}
                if repeated:
                    detail[key]["assignment_absolute"] = interval(data[1])
                    detail[key]["outside_absolute"] = interval(data[2])
        report["curves"][k] = dict(scores=scores, gain_of_rank=detail)
    return report


if __name__=="__main__":
    results = {name:study(load(name)) for name in ("twin","taste")}
    (HERE/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    for name,data in results.items():
        print(name, data.get("stable"), data.get("dissent"))
        for k,v in data["curves"][16]["scores"].items():
            print(k, {n:round(s,4) for n,s in v.items()})
