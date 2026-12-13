"""Calibrate on development users, freeze, evaluate on later entrants."""

import json

import numpy as np
from scipy.spatial.distance import cdist

from .data import BUDGETS, HERE, source
from .model import Catalogue, numeric, private, tune


def donors(cat, dev, rows, k):
    """Nearest development profile, with replacement, using only support summaries."""

    def stats(h):
        return [
            h.scores[:k].mean(),
            h.scores[:k].std(),
            cat.quality[h.support[:k]].mean(),
            np.log1p(len({w for a in h.tags[:k] for w in a})),
        ]

    pool = np.array([stats(h) for h in dev])
    x = np.array([stats(h) for h in rows])
    sd = pool.std(0).clip(0.001)
    return cdist(x / sd, pool / sd).argmin(axis=1)


def features(cat, h, k):
    offset, cf, x, new = numeric(cat, h, k)
    u, v, hit = private(cat, h, k, h.target)
    design = {"ratings": x, "unsigned": np.c_[x, u], "signed": np.c_[x, u, v]}
    return offset, cf, design, hit, new


def train(cat, rows, k):
    batch = [features(cat, h, k) for h in rows]
    resid = [h.labels - b[0] for b, h in zip(batch, rows)]
    weights, info = {}, {}
    for name in batch[0][2]:
        design = [b[2][name] for b in batch]
        model, info[name] = tune(design, resid)
        intercept = np.mean([(y - model(x)).mean() for y, x in zip(resid, design)])
        weights[name] = model, intercept
    return weights, info


def estimate(cat, h, other, k, weights):
    base, cf, x, hit, new = features(cat, h, k)
    scores = {"population": cat.quality[h.target], "bias": base, "cf": base + cf}
    for name, (w, b) in weights.items():
        scores[name] = base + w(x[name]) + b
    w, b = weights["signed"]
    # Mismatches are diagnostics only. Only the tag block changes.
    for name, donor, rot in (("rotate", h, True), ("other", other, False)):
        u, v, _ = private(cat, donor, k, h.target, rotate=rot)
        scores[name] = base + w(np.c_[x["ratings"], u, v]) + b
    masks = {"all": np.ones_like(hit), "hit": hit, "miss": ~hit, "genre": new, "hit_genre": new & hit}
    return scores, masks


def person(y, scores, choose):
    y = y[choose]
    i, j = np.triu_indices(len(y), 1)
    d = y[i] - y[j]
    pop = scores["population"][choose]
    wrong = d * (pop[i] - pop[j]) < 0
    results = {}
    for name, s in scores.items():
        pred = s[choose]
        correct = 0.5 + 0.5 * np.sign(d * (pred[i] - pred[j]))
        results[name] = {
            "contrast": np.var(y - pred, ddof=1),
            "mse": np.square(y - pred).mean(),
            "order": correct[d != 0].mean() if np.any(d != 0) else np.nan,
            "reversal": correct[wrong].mean() if np.any(wrong) else np.nan,
        }
    return results


def summary(rows, focal="signed", controls=("ratings", "unsigned", "rotate", "other")):
    metrics = {}
    for m in rows[0]["population"]:
        x = {key: np.array([r[key][m] for r in rows]) for key in rows[0]}
        valid = np.isfinite(x[focal])
        x = {key: vals[valid] for key, vals in x.items()}
        n = int(valid.sum())
        if not n:
            continue
        # Reuse paired bootstrap samples across every comparison.
        draw = np.random.default_rng(839).integers(n, size=(3000, n))
        summary = {key: float(vals.mean()) for key, vals in x.items()}
        intervals = {}
        for key in controls:
            gain = (x[focal] - x[key]) * (1 if m in ("order", "reversal") else -1)
            lo, hi = np.quantile(gain[draw].mean(1), [0.025, 0.975])
            intervals[key] = [float(gain.mean()), float(lo), float(hi)]
        metrics[m] = {"people": n, "mean": summary, focal + "_gain": intervals}
    return metrics


def evaluate(cat, dev, test, k):
    print(f"Fitting {k} observations", flush=True)
    weights, tuning = train(cat, dev, k)
    donor = donors(cat, dev, test, k)
    samples, counts = {}, {}
    for h, j in zip(test, donor):
        scores, masks = estimate(cat, h, dev[j], k, weights)
        for name, mask in masks.items():
            if mask.sum() < 2:
                continue
            counts[name] = counts.get(name, 0) + int(mask.sum())
            samples.setdefault(name, []).append(person(h.labels, scores, mask))
    result = {key: dict(ratings=counts[key], **summary(rows)) for key, rows in samples.items()}
    for key in result:
        r = result[key]["contrast"]
        print(
            key,
            r["people"],
            np.round(list(r["mean"].values()), 5),
            np.round(r["signed_gain"]["ratings"], 5),
            flush=True,
        )
    return {"tuning": tuning, "results": result}


def run():
    t, m, ref, dev, test = source()
    cat = Catalogue(t, m, ref)
    print("Loaded", len(dev), "development", len(test), "test", len(cat.words), "old tags", flush=True)
    result = {
        "catalogue_films": len(m),
        "historical_ratings": int(ref["count"].sum()),
        "historical_tag_triples": int(cat.tags.sum()),
        "community_vocabulary": len(cat.words),
        "development_people": len(dev),
        "development_ratings": sum(len(h.target) for h in dev),
        "test_people": len(test),
        "test_ratings": sum(len(h.target) for h in test),
    }
    for k in reversed(BUDGETS):
        result[str(k)] = evaluate(cat, dev, test, k)
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
