"""Fit gates without target labels. Freeze the interview, then score predictions."""
import json
import numpy as np
import pandas as pd

from brain.data import load
from brain.discovery import Growth
from brain.encode import vectors
from brain.evaluate import interval, mse, match
from brain.model import center, regression, solve, unit
from studies.encoders.encode import HERE as ENCODERS, text_hash
from .inputs import HERE, sources


def prepare(p):
    j, s, mu, sd, x, y, h = sources(p)
    val, v = p.people("dev"), p.columns("dev")
    q = np.nan_to_num(p.answers[np.ix_(val,j)] - mu) / sd
    dev = p.answers[np.ix_(val,v)]
    prior = p.semantics().prior.to_numpy()[v]
    with np.load(ENCODERS/f"{p.name}.npz") as f:
        assert f["digest"].item() == text_hash(p)
        embeddings = {"Qwen":f["raw"].astype(float), "endpoint":f["signed"].astype(float),
                      "MiniLM":vectors(p)}
    rules = pd.read_csv(HERE/f"{p.name}_axes.csv",index_col="item")
    assert rules.index.is_unique and set(rules.index)==set(p.items.index)
    assert np.isin(rules.values,range(-2,3)).all()
    rubric = {k:rules.loc[p.items.index,k].to_numpy(float) for k in rules}
    return j, mu, sd, Growth(h,s,v,x,y,regression(x,y,q,.35),dev,prior,embeddings,rubric)


def train(p,j,mu,sd,bank,h):
    # Same final distillation as the portable model. Fit participants only.
    ref = p.people("fit")
    other = np.r_[bank.train, bank.val]
    _, y = center(p.answers[np.ix_(ref,other)])
    a = h[other]
    z = y @ solve(a @ a.T, a, 2.)
    weights = regression(bank.history,z,np.eye(len(j)),.35)
    return dict(indices=j, mean=mu, scale=sd, weights=weights, basis=h,
                prior=p.semantics().prior.to_numpy(), items=p.items.index.to_numpy(str))


def predict(model,history,targets):
    q = np.nan_to_num((history - model["mean"]) / model["scale"])
    return np.clip(model["prior"][targets] + q @ model["weights"] @ model["basis"][targets].T,1,5)


def run(name, repeats=32):
    p = load(name)
    j,mu,sd,g = prepare(p)
    h0 = g.base
    raw, a = g.fit(include_rules=False)
    h, b = g.fit()
    # Four additional controls. "all" includes no outcome-driven selection.
    text = g.embeddings["Qwen"]
    all_rules = np.column_stack(list(g.rubrics.values()))
    bases = {"fixed":h0, "fixed_plus_qwen":np.c_[h0,unit(text)],
             "all_rubrics":np.c_[h0,unit(all_rules)],
             "projected":raw, "dynamic":h}
    models = {k:train(p,j,mu,sd,g,features) for k,features in bases.items()}
    np.savez_compressed(HERE/f"{name}_model.npz", **models["dynamic"])
    # Two separate controls. Apply the full selection procedure to a null
    # association, and force the exact same number of axes as the selected model.
    rng = np.random.default_rng(291)
    sham, matched, counts = [], [], []
    for _ in range(repeats):
        fake,_ = g.fit(rng=rng)
        counts.append(fake.shape[1]-h0.shape[1])
        sham.append(train(p,j,mu,sd,g,fake))
        f = h.copy()
        for cols in (g.train, g.val, p.columns("test")):
            f[cols,h0.shape[1]:] = rng.permutation(f[cols,h0.shape[1]:])
        matched.append(train(p,j,mu,sd,g,f))

    people, t = p.people("test"), p.columns("test")
    obs = p.answers[np.ix_(people,j)]
    truth = p.answers[np.ix_(people,t)]
    blocks = p.items.block.to_numpy()[t]
    forecasts = {k:predict(m,obs,t) for k,m in models.items()}
    errors = {k:mse(truth,f) for k,f in forecasts.items()}
    for key,controls in (("sham_selection",sham), ("matched_width",matched)):
        errors[key] = np.mean([mse(truth,predict(m,obs,t)) for m in controls],axis=0)
    scores = {k:dict(mse=float(v.mean()),gain_of_dynamic=interval(v-errors["dynamic"]))
              for k,v in errors.items()}
    by_block = {block:interval(mse(truth[:,blocks==block], forecasts["fixed"][:,blocks==block]) -
                                mse(truth[:,blocks==block], forecasts["dynamic"][:,blocks==block]))
                for block in np.unique(blocks)}
    pairing = {k:match(obs,truth,forecasts[k],blocks) for k in ["fixed","dynamic"]}
    return dict(people=len(people), items=len(t), projected_trace=a, joint_trace=b,
                sham_width=float(np.mean(counts)),sham_repeats=repeats,scores=scores,
                gain_over_fixed_by_block=by_block, identity=pairing)


if __name__=="__main__":
    results = {name:run(name) for name in ("twin","taste")}
    (HERE/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    for name,d in results.items():
        print(name,d["joint_trace"])
        print({k:round(v["mse"],5) for k,v in d["scores"].items()})
        print(d["scores"]["fixed"],d["gain_over_fixed_by_block"])
