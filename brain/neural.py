"""Few-shot, target-independent encoding of a person as a small numerical vector.

This is an exploratory matched-capacity comparison after the original holdout
study. Fit uses only source questions and the development-domain questionnaires
from the fitting cohort. No outcome from a test domain enters either encoder.
"""
import json

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge

from .data import load, ROOT
from .design import probes
from .encode import vectors
from .evaluate import interval, mse, selected
from .model import center, fit, solve, unit
from .select import configuration


def encode_items(x):
    return np.c_[np.full(len(x), .5), unit(x)]


class Portable:
    """Frozen 16-answer interview. A person vector can score any compatible item."""
    def __init__(self, probes, mean, scale, weights, bias, axes):
        self.probes, self.mean, self.scale = probes, mean, scale
        self.weights, self.bias, self.axes = weights, bias, axes

    def encode(self, answers):
        x = np.asarray(answers, dtype=float)
        if x.shape[-1] != len(self.probes) or np.any((x < 1) | (x > 5)):
            raise ValueError("Use one 1–5 rating per probe, or NaN if missing")
        z = np.nan_to_num((x - self.mean)/self.scale)
        for i,(w,b) in enumerate(zip(self.weights, self.bias, strict=True)):
            z = z@w + b
            if i+1 < len(self.weights):
                z = np.tanh(z)
        return z

    def predict(self, z, features):
        phi = encode_items(features[list(self.axes)].to_numpy(float))
        return np.clip(features.prior.to_numpy() + np.asarray(z) @ phi.T, 1, 5)

    def save(self, path):
        meta = dict(probes=np.asarray(self.probes, dtype=str), axes=np.asarray(self.axes, dtype=str),
                    mean=self.mean, scale=self.scale)
        np.savez_compressed(path, **meta, **{f"w{i}":v for i,v in enumerate(self.weights)},
                            **{f"b{i}":v for i,v in enumerate(self.bias)})

    @classmethod
    def read(cls, path):
        with np.load(path, allow_pickle=False) as data:
            n = len([k for k in data.files if k.startswith("w")])
            return cls(data["probes"], data["mean"], data["scale"],
                       [data[f"w{i}"] for i in range(n)], [data[f"b{i}"] for i in range(n)], data["axes"])


def train(panel, representation):
    cfg = configuration(panel.name, False)
    src, dev = panel.columns("source"), panel.columns("dev")
    # Same pre-target interview as the later-wave experiment.
    task = selected(fit(panel, dev, False), cfg)
    questions = src[probes(task, cfg["design"], 16)]
    outcomes = np.setdiff1d(np.r_[src,dev], questions)
    people = panel.people("fit")
    mu, x = center(panel.answers[np.ix_(people, questions)])
    scale = x.std(0).clip(.01)
    x /= scale
    _, y = center(panel.answers[np.ix_(people, outcomes)])
    features = panel.semantics()
    if representation == "text":
        features = pd.DataFrame(vectors(panel), index=features.index)
        features.columns = [f"f{i}" for i in features.columns]
        features["prior"] = panel.semantics().prior
    axes = features.columns.drop("prior")
    h = encode_items(features.iloc[outcomes][axes].values)
    # Targets for distillation are whole response functions, estimated using
    # the reference person's other answers only. Shared projection for both fits.
    z = y @ solve(h @ h.T, h, 2.)
    ridge = Ridge(alpha=.35 * len(x)).fit(x, z)
    linear = Portable(panel.items.index[questions], mu, scale, [ridge.coef_.T], [ridge.intercept_], axes)
    mlp = MLPRegressor(hidden_layer_sizes=(32,), activation="tanh", solver="adam",
                       learning_rate_init=.005, early_stopping=True, validation_fraction=.2,
                       n_iter_no_change=12, random_state=174, max_iter=1300, tol=.001, alpha=.1)
    mlp.fit(x,z)
    neural = Portable(linear.probes, mu, scale, mlp.coefs_, mlp.intercepts_, axes)
    np.testing.assert_allclose(neural.encode(panel.answers[np.ix_(people, questions)]),mlp.predict(x),atol=1e-10)
    return linear, neural, features


def run(name):
    panel = load(name)
    report = {}
    for rep in ("signed", "text"):
        linear, neural, features = train(panel,rep)
        people = panel.people("test")
        j = panel.items.index.get_indexer(linear.probes)
        y = panel.answers[np.ix_(people, j)]
        t = panel.columns("test")
        target = features.iloc[t]
        tests = {"test": (y, target, panel.answers[np.ix_(people,t)])}
        if rep == "signed":
            path = ROOT / f"results/{name}_encoder.npz"
            linear.save(ROOT / f"results/{name}_linear.npz")
            neural.save(path)
            neural = Portable.read(path)
            if name == "twin":
                from studies.future.panel import source, FILES, fetch
                _, ids, subset, _, hist, order, future, t_sub = source()
                assert list(neural.probes) == list(panel.items.index[panel.columns("source")[order[:16]]])
                truth = pd.read_csv(fetch("followup.csv",FILES),skiprows=[1,2],
                                    usecols=["TWIN_ID",*future.index]).set_index("TWIN_ID").loc[ids,future.index]
                tests["future"] = (hist[:,order[:16]],future,truth.to_numpy(float))
                direct = pd.read_csv(ROOT/"studies/future/forecasts.csv",header=None,index_col=0).to_numpy()
                matched = truth.to_numpy(float)[np.ix_(subset,t_sub)]
                ref = mse(matched,direct)
                report["direct_difference"] = {}
                for kind,encoder in [("linear",linear),("neural",neural)]:
                    outputs = encoder.predict(encoder.encode(hist[subset][:,order[:16]]),future.iloc[t_sub])
                    report["direct_difference"][kind] = interval(ref-mse(matched,outputs))
        for study,(answers,items,labels) in tests.items():
            pred = neural.predict(neural.encode(answers),items)
            ref = linear.predict(linear.encode(answers),items)
            a,b,c = mse(labels,pred),mse(labels,ref),mse(labels,items.prior.values)
            report[rep+"_"+study] = dict(n=len(labels), questions=len(items), prior=c.mean(),
                linear=b.mean(), neural=a.mean(), dimensions=len(neural.axes)+1,
                parameters=sum(v.size for v in [*neural.weights,*neural.bias]),
                gain_vs_linear=interval(b-a), gain_vs_prior=interval(c-a))
    return report


if __name__ == "__main__":
    results = {name:run(name) for name in ("twin","taste")}
    text = json.dumps(results, indent=2, allow_nan=False)
    print(text)
    (ROOT/"results/neural.json").write_text(text+"\n")
