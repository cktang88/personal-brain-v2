"""Individual prediction diagnostics with participant-level resampling."""

import numpy as np

from .learn import rps
from .panel import GROUPS, LEVELS


def losses(p, y):
    """Exact choice uses a mode. Absolute loss uses a median, normalized by scale."""
    assert p.shape == y.shape
    assert np.isfinite(p).all() and p.min() >= -1e-10 and p.max() <= 1 + 1e-10
    pmf = -np.diff(p, axis=-1, prepend=1, append=0)
    assert pmf.min() >= -1e-10
    truth = y.sum(axis=-1)
    median = (p > 0.5).sum(axis=-1)
    scores = rps(p, y)
    result = {
        "rps": scores.mean(1),
        "exact": (pmf.argmax(axis=-1) == truth).mean(1),
        "mae": (np.abs(median - truth) / (LEVELS - 1)).mean(1),
    }
    result.update({name + "_rps": scores[:, sl].mean(1) for name, sl in GROUPS.items()})
    return result


def matched(p, y, strata):
    """All pairs with identical self-reported party and ideology, tie = half."""
    i, j = np.nonzero(np.triu((strata[:, None] == strata[None]).all(axis=2), k=1))
    if len(i) == 0:
        return {}

    # Evaluate which predicted profile belongs to which person. Removing each
    # person's family mean makes a tendency to rate all items highly unhelpful.
    def pattern(a):
        out = a.sum(axis=2) / (LEVELS - 1)
        for sl in GROUPS.values():
            out[:, sl] -= out[:, sl].mean(axis=1, keepdims=True)
        return out

    delta_p = pattern(p[i]) - pattern(p[j])
    delta_y = pattern(y[i]) - pattern(y[j])
    advantage = (delta_p * delta_y).sum(axis=1)
    correct = (advantage > 1e-10).astype(float) + 0.5 * (np.abs(advantage) <= 1e-10)
    # Average over all wrong identity assignments within the same stratum.
    # Give each eligible person equal weight, regardless of group size.
    ids, wrong = np.r_[i, j], np.r_[j, i]
    own = rps(p, y).mean(1)
    swapped = rps(p[wrong], y[ids]).mean(1)
    count = np.bincount(ids)
    ok = count > 0
    lift = np.bincount(ids, weights=swapped - own[ids])[ok] / count[ok]
    result = {"pairs": len(i), "eligible": int(ok.sum()), "pattern_match": correct.mean(),
              "matched_swap_rps_cost": lift.mean()}

    # Leave out all pairs involving a person together, avoiding the fiction
    # of independent pairs. Use every participant, including singleton strata.
    degree = np.bincount(ids, minlength=len(y))
    incident = np.bincount(ids, np.r_[correct, correct], minlength=len(y))
    if degree.max() < len(i):
        leave_out = (correct.sum() - incident) / (len(i) - degree)
        se = np.sqrt(len(y) - 1) * leave_out.std()
        result["pattern_match_jackknife_se"] = se
    return result


def interval(values):
    """Percentile interval conditional on the fitted predictors and fixed item set."""
    idx = np.random.default_rng(741).integers(len(values), size=(4000, len(values)))
    lo, hi = np.percentile(values[idx].mean(axis=1), [2.5, 97.5])
    return {"estimate": values.mean(), "low": lo, "high": hi}


def evaluate(predictions, y, strata):
    metrics = {k: losses(p, y) for k, p in predictions.items()}
    results = {"n": len(y), "metrics": {}, "paired_rps_gains": {}}
    for name, scores in metrics.items():
        result = {k: v.mean() for k, v in scores.items()}
        result.update(matched(predictions[name], y, strata))
        result["rps_interval"] = interval(scores["rps"])
        result["exact_interval"] = interval(scores["exact"])
        results["metrics"][name] = result
    for candidate in ("residual_human", "residual_all"):
        results["paired_rps_gains"][candidate] = {
            baseline: interval(scores["rps"] - metrics[candidate]["rps"])
            for baseline, scores in metrics.items() if candidate != baseline
        }
    return results
