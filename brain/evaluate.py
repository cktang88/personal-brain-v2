"""Score the frozen interview. Scores are per held-out human before averaging."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .data import load
from .design import probes
from .model import fit
from .select import BUDGETS, REPORT, configuration


def selected(task, cfg):
    if task.labeled is None:
        task.tune_proxy(2., cfg["loading"])
    return task


def method(cfg, k):
    key = min(cfg["penalty"], key=lambda s: abs(int(s) - k))
    return cfg["method"] + ":" + str(cfg["penalty"][key])


def mse(y, pred):
    return np.nanmean((y - pred)**2, axis=1)


@lru_cache(maxsize=8)
def draws(n):
    rng = np.random.default_rng(2417)
    return rng.multinomial(n, np.ones(n)/n, 3000).astype(float) / n


def interval(x):
    """Paired percentile bootstrap. Never treat cells as independent people."""
    x = np.asarray(x)
    lo, hi = np.percentile(draws(len(x)) @ x, [2.5, 97.5])
    return {"mean": float(x.mean()), "low": float(lo), "high": float(hi)}


def centered(a, groups):
    out = a.copy()
    for name in np.unique(groups):
        cols = groups == name
        part = out[:, cols]
        out[:, cols] -= np.nanmean(part, 1, keepdims=True)
    return out


def measure(y, pred, groups, levels):
    scale = (levels - 1.) / 4.
    hit = np.where(np.isfinite(y), np.rint((pred - 1)*scale) == (y-1)*scale, np.nan)
    # Center prediction and truth with identical masks before comparing differences.
    err = centered(y - pred, groups)
    return {"mse": mse(y, pred), "mae": np.nanmean(np.abs(y-pred), axis=1),
            "exact": np.nanmean(hit, axis=1),
            "within": np.nanmean(err**2, axis=1)}


def match(history, y, pred, groups):
    """Pair without replacement on observed mean and SD, without using outcomes."""
    h = np.nan_to_num(history, nan=3.)
    style = np.c_[h.mean(1), h.std(1)]
    distance = cdist(style, style)
    np.fill_diagonal(distance, np.inf)
    # Greedy nearest remaining neighbor, from a fixed random ordering.
    pairs = []
    unused = np.ones(len(history), bool)
    for i in np.random.default_rng(142).permutation(len(history)):
        if unused[i] and unused.sum() > 1:
            j = np.argmin(np.where(unused, distance[i], np.inf))
            unused[[i, j]] = False
            pairs.append((i, j))
    i, j = np.array(pairs).T
    correct = mse(y[i], pred[i]) + mse(y[j], pred[j])
    wrong = mse(y[i], pred[j]) + mse(y[j], pred[i])
    # Which prediction belongs to which person? Ignore all domain-level shifts.
    observed = centered(y[i] - y[j], groups)
    dot = np.nansum(observed * (pred[i] - pred[j]), 1)
    return {"pairs": len(i), "matched_distance": float(distance[i, j].mean()),
            "swap_cost": interval(.5 * (wrong - correct)),
            "pattern_assignment": interval((dot > 1e-9) + .5 * (np.abs(dot) <= 1e-9))}


def evaluate(task, cfg, histories, truth, items, orders=16):
    """histories are held-out source rows. Truth is used only by scoring functions."""
    # Query selection is frozen before any test answers are revealed.
    task = selected(task, cfg)
    order = probes(task, cfg["design"], 64)
    greedy = probes(task, "greedy", 64)
    semantic = probes(task, "semantic", 64)
    random = [probes(task, "random", 64, 6111 + i) for i in range(orders)]
    groups, levels = items.block.to_numpy(), items.levels.to_numpy()
    result = dict(n=len(truth), questions=truth.shape[1], cells=int(np.isfinite(truth).sum()),
                  config=cfg, order=order.tolist(), budgets={})
    for k in BUDGETS:
        j = order[:k]
        h = histories[:, j]
        learner = method(cfg, k)
        reg = "ridge:" + str(cfg["ridge"][str(k)])
        comparison = {"selected": learner, "prior": "prior", "style": "style",
                      "ridge": reg, "knn": "knn:40", "lowrank": "lowrank:12", "rbf": "rbf:2"}
        if task.labeled is None:
            comparison.update({"personal": "personal:anchored", "transfer_text": "transfer:text",
                               "transfer_signed": "transfer:signed", "personal_text": "personal:text",
                               "scale_proxy": "transfer:style"})
        preds = {name: task.predict(j, h, m) for name, m in comparison.items()}
        if task.labeled is None:
            # End-to-end zero cohort control. The plan also uses no reference answers.
            s = semantic[:k]
            preds["no_cohort"] = task.predict(s, histories[:, s], "personal:anchored")
        preds["greedy_ridge"] = task.predict(greedy[:k], histories[:, greedy[:k]], reg)
        preds["greedy_selected"] = task.predict(greedy[:k], histories[:, greedy[:k]], learner)
        stats = {name: measure(truth, p, groups, levels) for name, p in preds.items()}
        # Average losses, not predictions. An ensemble would consume extra answers.
        draws_stats = [measure(truth, task.predict(r[:k], histories[:, r[:k]], learner),
                               groups, levels) for r in random]
        stats["random"] = {m: np.mean([s[m] for s in draws_stats], axis=0)
                           for m in stats["prior"]}
        scores = {}
        for name, data in stats.items():
            entry = {m: float(v.mean()) for m, v in data.items()}
            gain = data["mse"] - stats["selected"]["mse"]
            entry.update(gain=interval(gain), fraction_beaten=float((gain > 0.).mean()))
            scores[name] = entry
        per_domain = {}
        for group in np.unique(groups):
            take = groups == group
            per_domain[group] = {n: float(mse(truth[:, take], p[:, take]).mean())
                                 for n, p in preds.items()}
        result["budgets"][str(k)] = {"scores": scores, "groups": per_domain,
                                     "matched": match(h, truth, preds["selected"], groups),
                                     "answers_received": float(np.isfinite(h).sum(1).mean())}
    return result


def main():
    curves = []
    for name in ("twin", "taste"):
        panel = load(name)
        people = panel.people("test")
        src, tgt = panel.columns("source"), panel.columns("test")
        for known, label in ((False, "new"), (True, "known")):
            task = fit(panel, tgt, known)
            result = evaluate(task, configuration(name, known), panel.answers[np.ix_(people, src)],
                              panel.answers[np.ix_(people, tgt)], panel.items.iloc[tgt])
            result["order"] = panel.items.index[src[result["order"]]].tolist()
            (REPORT / f"{name}_{label}.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
            for k, row in result["budgets"].items():
                for model, stats in row["scores"].items():
                    curves.append((name, label, int(k), model, *(stats[m] for m in
                                   ("mse", "mae", "exact", "within"))))
            print(name, label, result["budgets"]["16"]["matched"], flush=True)
    df = pd.DataFrame(curves, columns="panel regime budget model mse mae exact within".split())
    df.to_csv(REPORT / "curves.csv", index=False, float_format="%.9g")
    print(df.pivot_table(index=["panel", "regime", "model"], columns="budget", values="mse").round(4))


if __name__ == "__main__":
    main()
