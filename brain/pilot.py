"""Pilot on development-only people and domains."""
import numpy as np
import pandas as pd

from .data import load
from .model import fit


def models(known):
    common = ["prior", "style", "knn:40", "knn:120", "lowrank:5", "lowrank:12",
              "ridge:0.1", "ridge:0.5", "ridge:2", "rbf:0.4", "rbf:2"]
    if not known:
        common += ["personal:style", "personal:text", "personal:signed", "personal:anchored",
                   "transfer:style", "transfer:text", "transfer:signed", "transfer:anchored"]
    return common


def run():
    rows = []
    for name in ("twin", "taste"):
        panel = load(name)
        people, source, target = panel.people("dev"), panel.columns("source"), panel.columns("dev")
        truth = panel.answers[np.ix_(people, target)]
        for known in (True, False):
            task = fit(panel, target, known)
            for seed in range(3):
                order = np.random.default_rng(seed).permutation(task.p)
                for k in [4, 16, 64]:
                    j = order[:k]
                    h = panel.answers[np.ix_(people, source[j])]
                    for method in models(known):
                        preds = task.predict(j, h, method)
                        rows.append((name, known, seed, k, method, np.nanmean((truth-preds)**2)))
    return pd.DataFrame(rows, columns="panel known seed k method mse".split())


if __name__ == "__main__":
    out = run()
    out.to_csv("results/pilot.csv", index=False)
    print(out.pivot_table(index=["panel","known","method"], columns="k", values="mse").round(4))
