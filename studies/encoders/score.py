"""Same person split, same questions, same prior, same estimator and regularization."""
import json

import numpy as np

from brain.data import load
from brain.design import probes
from brain.encode import vectors
from brain.evaluate import interval, mse, selected
from brain.model import center, fit, regression, solve
from brain.neural import encode_items
from brain.select import configuration
from .encode import HERE, text_hash


def scores(name):
    p = load(name)
    fit_ids, test = p.people("fit"), p.people("test")
    src, dev, targets = (p.columns(a) for a in ("source","dev","test"))
    conf = configuration(name,False)
    plan = selected(fit(p,dev,False),conf)
    semantic = p.semantics()
    reps = {"MiniLM":vectors(p), "explicit":semantic.drop(columns="prior").values}
    with np.load(HERE/f"{name}.npz") as f:
        assert f["digest"].item()==text_hash(p)
        reps.update(Qwen3=f["raw"].astype(float), Qwen3_endpoints=f["signed"].astype(float))
    out = {}
    for count in (4,8,16,32):
        j = src[probes(plan,conf["design"],count)]
        rest = np.setdiff1d(np.r_[src,dev],j)
        mu,x = center(p.answers[np.ix_(fit_ids,j)])
        scale = x.std(0).clip(.01)
        q = np.nan_to_num(p.answers[np.ix_(test,j)]-mu)/scale
        _,responses = center(p.answers[np.ix_(fit_ids,rest)])
        prior = semantic.prior.values[targets]
        y = p.answers[np.ix_(test,targets)]
        errors = {"prior":mse(y,prior)}
        # Calculate the linear map once. Associate response functions with a
        # person first, or move the feature projection after it by associativity.
        residual = regression(x/scale,responses,q,.35)
        for label, features in reps.items():
            z = encode_items(features.astype(float))
            weights = solve(z[rest]@z[rest].T,z[rest]@z[targets].T,2.)
            pred = np.clip(prior + residual@weights,1.,5.)
            errors[label] = mse(y,pred)
        out[count] = {key:dict(mse=float(err.mean()),gain_over_minilm=interval(errors["MiniLM"]-err),
                               gain_over_explicit=interval(errors["explicit"]-err))
                      for key,err in errors.items()}
    return out


if __name__=="__main__":
    report = {name:scores(name) for name in ("twin","taste")}
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for name,result in report.items():
        print(name, result[16])
