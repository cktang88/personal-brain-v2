"""Model selection confined to development participants AND development domains."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT, load
from .design import branch, probes
from .model import fit

BUDGETS = (2, 4, 8, 16, 32, 64)
REPORT = ROOT / "results"
CONFIG = REPORT / "selected.json"
METHODS = ["ridge", "curved", "filtered", "joint"]
GRID = (.10, .35, 1., 2.)
DESIGNS = ("greedy", "replicate", "contrast")


def development(panel, known):
    people, source, target = panel.people("dev"), panel.columns("source"), panel.columns("dev")
    truth = panel.answers[np.ix_(people, target)]
    task = fit(panel, target, known)
    rows = []
    # Pilot showed a benefit to smoothing the projection, compare a fixed
    # common setting with or without positioning questions on the rating scale.
    for loading in ([0.] if known else [0., .35, 2.]):
        if not known:
            task.tune_proxy(2., loading)
        for design in DESIGNS:
            order = probes(task, design, max(BUDGETS))
            plans = np.tile(order, (len(people), 1))
            for k in BUDGETS:
                if k in (8, 16):
                    r = k // 2
                    for j in np.unique(plans[:, :r], axis=0):
                        take = (plans[:, :r] == j).all(1)
                        past = panel.answers[np.ix_(people[take], source[j])]
                        plans[take] = branch(task, j, past, design, max(BUDGETS))
                for adapt in (False, True):
                    plan = plans[:, :k] if adapt else np.tile(order[:k], (len(people), 1))
                    batches = []
                    for j in np.unique(plan, axis=0):
                        take = (plan == j).all(1)
                        batches.append((j, take, panel.answers[np.ix_(people[take], source[j])]))
                    for method in METHODS:
                        for penalty in GRID:
                            pred = np.empty_like(truth)
                            for j, take, history in batches:
                                pred[take] = task.predict(j, history, f"{method}:{penalty}")
                            mse = np.nanmean(np.nanmean((pred - truth)**2, 1))
                            rows.append((loading, design, adapt, k, method, penalty, mse))
    return pd.DataFrame(rows, columns="loading design adaptive budget method penalty mse".split())


def choose(d):
    # Prefer a single, reproducible interview to answer-dependent branching
    # unless the latter has a substantial advantage on development domains.
    cols = ["loading", "design", "adaptive", "method", "budget"]
    def rank(df):
        return df.groupby(cols).mse.min().groupby(level=[0, 1, 2, 3]).mean().sort_values()
    scores = rank(d)
    fixed = rank(d[~d.adaptive])
    if scores.min() < .99 * fixed.min():
        raise RuntimeError("Material adaptive advantage. Review before testing.")
    loading, design, _, method = fixed.index[0]
    selected = d[(d.loading == loading) & (d.design == design) & ~d.adaptive]
    def penalties(m):
        a = selected[selected.method == m]
        return {str(int(r.budget)): r.penalty
                for r in a.loc[a.groupby("budget").mse.idxmin()].itertuples()}
    return {"loading": float(loading), "design": design, "method": method,
            "penalty": penalties(method), "ridge": penalties("ridge"),
            "dev_mse": float(fixed.min()), "adaptive_dev_mse": float(rank(d[d.adaptive]).min())}


def configuration(name, known):
    return json.loads(CONFIG.read_text())[name]["known" if known else "new"]


def main():
    REPORT.mkdir(exist_ok=True)
    records, chosen = [], {}
    for name in ("twin", "taste"):
        panel = load(name)
        chosen[name] = {}
        for label, known in [("new", False), ("known", True)]:
            d = development(panel, known)
            chosen[name][label] = choose(d)
            records.append(d.assign(panel=name, regime=label))
            print(name, label, chosen[name][label], flush=True)
    pd.concat(records).to_csv(REPORT / "development.csv.gz", index=False, float_format="%.10g",
                              compression={"method": "gzip", "mtime": 0})
    CONFIG.write_text(json.dumps(chosen, indent=2) + "\n")


if __name__ == "__main__":
    main()
