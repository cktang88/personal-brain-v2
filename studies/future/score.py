import json

import numpy as np
import pandas as pd

from brain.data import fetch
from brain.evaluate import interval, match, measure, method, selected
from brain.select import configuration, BUDGETS
from brain.session import combine, unseen_task
from .panel import FILES, HERE, source


def summary(truth, items, forecasts, reference, history):
    groups, levels = items.block.values, items.levels.values
    stats = {k: measure(truth, y, groups, levels) for k, y in forecasts.items()}
    out = {}
    for k, data in stats.items():
        info = {a: float(b.mean()) for a, b in data.items()}
        info["gain_vs_" + reference] = interval(stats[reference]["mse"] - data["mse"])
        info["matched"] = match(history, truth, forecasts[k], groups)
        out[k] = info
    return out


def main():
    panel, ids, direct, _, h, order, items, t = source()
    cfg = configuration("twin", False)
    task = selected(unseen_task(panel, items), cfg)
    estimates = {}
    for k in BUDGETS:
        obs, past = order[:k], h[:, order[:k]]
        estimates[k] = {name: task.predict(obs, past, m) for name, m in
                        [("prior", "prior"), ("style", "style"), ("selected", method(cfg, k)),
                         ("personal", "personal:anchored"), ("ridge", "ridge:" + str(cfg["ridge"][str(k)]))]}
    llm = pd.read_csv(HERE / "forecasts.csv", header=None, index_col=0)
    assert list(llm.index) == [f"f{i:03}" for i in range(192)]
    assert llm.shape == (192, 12) and ((llm >= 1) & (llm <= 5)).all().all()
    b = llm.to_numpy()
    small = {name: y[np.ix_(direct, t)] for name, y in estimates[16].items()}
    small.update(direct_model=b, combined=combine(small["selected"], b),
                 average=.5 * (small["selected"] + b))
    truth = pd.read_csv(fetch("followup.csv", FILES), skiprows=[1,2],
                        usecols=["TWIN_ID", *items.index]).set_index("TWIN_ID").loc[ids, items.index]
    y = truth.to_numpy(float)
    assert np.isin(y, [1, 2, 3, 4, 5]).all()
    out = {"n": len(ids), "cells": y.size, "interview": panel.items.index[panel.columns("source")[order]].tolist(),
           "direct_items": items.index[t].tolist(), "direct_n": len(direct),
           "all": {k: summary(y, items, preds, "prior", h[:, order[:k]]) for k, preds in estimates.items()},
           "direct": summary(y[np.ix_(direct,t)], items.iloc[t], small, "direct_model", h[direct][:,order[:16]])}
    print("held out", len(ids), y.size)
    for row in (out["all"][16], out["direct"]):
        for name, values in row.items():
            print(name, values["mse"], values["exact"], values["matched"]["pattern_assignment"]["mean"],
                  next(v for k, v in values.items() if k.startswith("gain_")))
    (HERE / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
