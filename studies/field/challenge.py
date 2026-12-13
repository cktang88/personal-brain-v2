"""Matched alternative models of the repeated risk/benefit contrast.

Fit receives three training objects and test histories on those same objects.
Neither the target object's early nor late answers are an argument to predict().
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, ndtr
from scipy.spatial.distance import cdist

from brain.evaluate import draws, interval
from brain.field import Field
from .score import grouped_regression, proxy

LEVELS = np.arange(-6, 7)
CONTRAST = np.array([[-1., 1.]])


def contrast(x):
    return x[..., 1] - x[..., 0]


def pooled(bank, history, encode):
    """Train on each other-object task. Remove object means before pooling."""
    xs, ys = [], []
    for j in range(bank.shape[1]):
        a = encode(np.delete(bank[:, :, 0], j, axis=1))
        y = contrast(bank[:, j, 1])
        xs.append(a - a.mean(0))
        ys.append(y - y.mean())
    query = encode(history) - encode(bank[:, :, 0]).mean(0)
    return np.vstack(xs), np.concatenate(ys), query


def kernel(x, y, q, length=1.0, penalty=.03):
    """Exact Gaussian RBF kernel ridge. Pool repeated inputs to reduce solve cost."""
    points, inv, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    means = np.bincount(inv.ravel(), weights=y) / counts
    def gram(a):
        return np.exp(-cdist(a, points, "sqeuclidean") / (2 * length**2))
    coeff = np.linalg.solve(gram(points) + np.diag(len(y)*penalty/counts), means)
    return gram(q) @ coeff


# Experimenter-written hypotheses. No parsing or human-written rationales.
# Each prediction is a step function whose weights are fitted using other people.
RULES = {
    "Any extreme risk triggers a warning.": lambda b, r: (r == 7).any(1),
    "High risk triggers a warning unless benefit is also high.":
        lambda b, r: ((r >= 6) & (b < 6)).any(1),
    "One high benefit with little risk suffices.": lambda b, r: ((b >= 6) & (r <= 3)).any(1),
    "The person sees danger in every case.": lambda b, r: (r > b).all(1),
    "The person sees net benefit in every case.": lambda b, r: (b > r).all(1),
    "The person sees both strong net benefit and strong net harm.":
        lambda b, r: ((b-r >= 3).any(1) & (r-b >= 3).any(1)),
    "Benefit and risk can both be very high.": lambda b, r: ((b >= 6) & (r >= 6)).any(1),
    "Risk and benefit always balance.": lambda b, r: (r == b).all(1),
}


def rules(a):
    return np.column_stack([rule(a[..., 0], a[..., 1]) for rule in RULES.values()]).astype(float)


def classes(bank, history, k=4, concentration=25., max_iter=150):
    """Person -> latent class -> object-specific joint categorical responses.

    Each object's joint table over two waves is shrunk toward its own pooled
    histogram. Within-object repeat dependence need not imply portability.
    Integrate over classes from early ratings and over source objects as a
    discrete empirical prior on the unknown target's conditional distribution.
    """
    n, d = bank.shape[:2]
    index = (contrast(bank) + 6).astype(int)
    joint = 13*index[:, :, 0] + index[:, :, 1]
    base = np.stack([np.bincount(z, minlength=169) / n for z in joint.T])
    rng = np.random.default_rng(823)
    prob = rng.dirichlet(np.ones(k), n)
    obj = np.arange(d)
    for _ in range(max_iter):
        prior = prob.mean(0)
        table = np.empty((d, 169, k))
        for j in obj:
            table[j] = concentration * base[j, :, None]
            np.add.at(table[j], joint[:, j], prob)
        table /= table.sum(1, keepdims=True)
        logp = np.log(prior) + np.log(table[obj, joint]).sum(1)
        updated = np.exp(logp - logsumexp(logp, axis=1, keepdims=True))
        delta = abs(updated-prob).max()
        prob = updated
        if delta < 1e-6:
            break
    pair = table.reshape(d, 13, 13, k)
    early = pair.sum(2)
    # A completely unseen early category contributes no class evidence.
    p = early[obj, (contrast(history)+6).astype(int)]
    p = np.where(p.sum(2, keepdims=True) > 0, p, 1.)
    w = prior * p.prod(1)
    posterior = w / w.sum(1, keepdims=True)
    late = pair.sum(1).mean(0)
    return posterior @ late.T


def predict(bank, history):
    f = Field.fit(bank @ CONTRAST.T)
    obs = [(j, 0, 0, contrast(history[:, j])) for j in range(history.shape[1])]
    value, cov = f.condition(obs)
    mu = f.mean[:, 1, 0]
    raw = grouped_regression(bank, bank.mean(0), history[:, :, None], CONTRAST, "points")
    x, y, q = pooled(bank, history, lambda a: a.mean(1))
    np.testing.assert_allclose(q @ np.linalg.solve(x.T@x + .05*len(y)*np.eye(2), x.T@y),
                               raw[:, 0], atol=1e-10)
    a, b, c = pooled(bank, history, lambda h: contrast(h).mean(1, keepdims=True))
    u, v, r = pooled(bank, history, rules)
    coef = np.linalg.solve(u.T@u + .03*len(u)*np.eye(u.shape[1]), u.T@v)
    shifts = {"field": value[:, 0], "raw_points": raw[:, 0], "rbf": kernel(x, y, q),
              "raw_points_penalty_03": q @ np.linalg.solve(x.T@x + .03*len(y)*np.eye(2), x.T@y),
              "rbf_contrast_only": kernel(a, b, c),
              "rules": r @ coef, "no_person": np.zeros(len(history))}
    point = {key: mu.mean() + z for key, z in shifts.items()}
    # The original field estimates only a personal deviation. Mix over source
    # object intercepts for a bounded, ordinal predictive distribution.
    sigma = np.sqrt((cov + f.noise + f.local).item())
    grid = LEVELS[:-1] + .5
    cdf = ndtr((grid - value[:, :, None] - mu[None, :, None]) / sigma).mean(1)
    gaussian = np.diff(cdf, axis=1, prepend=0., append=1.)
    pmf = (contrast(bank[:, :, 1])[..., None] == LEVELS).mean((0, 1))
    mass = {"field": gaussian, "no_person": np.broadcast_to(pmf, gaussian.shape),
            "classes": classes(bank, history)}
    point["classes"] = mass["classes"] @ LEVELS
    return point, mass, coef


def disagreements(errors, masks):
    """Cases that flip the sign of the personalized shift, defined before scoring."""
    e = {k: np.column_stack(v) for k, v in errors.items()}
    centered = {k: (v - v.mean(0))**2 for k, v in e.items()}
    out = {}
    for key in masks:
        mask = np.column_stack(masks[key])
        if not mask.any():
            continue
        out[key] = {"cases": int(mask.sum()), "all_cases": int(mask.size),
                    "individual_squared_error": {
                        tag: float(centered[tag][mask].mean()) for tag in (key, "field", "no_person")}}
    return out


def study(x, op, train, test, names):
    np.testing.assert_array_equal(op, CONTRAST)
    errors, ranked, domains, weights = {}, {}, {}, {}
    masks = {k: [] for k in ("rules", "rbf", "classes")}
    for j, name in enumerate(names):
        bank = np.delete(x[train], j, axis=1)
        history = np.delete(x[test, :, 0], j, axis=1)
        point, mass, coef = predict(bank, history)
        weights[name] = dict(zip(RULES, coef.tolist()))
        for key in masks:
            masks[key].append((point[key] - point["no_person"])*
                              (point["field"] - point["no_person"]) < -1e-10)
        truth = contrast(x[test, j, 1])
        domains[name] = {}
        for key, p in point.items():
            err = truth - p
            errors.setdefault(key, []).append(err)
            domains[name][key] = float(err.var(ddof=1))
        for key, p in mass.items():
            np.testing.assert_allclose(p.sum(1), 1)
            assert np.all(p >= -1e-10)
            diff = p.cumsum(1)[:, :-1] - (truth[:, None] <= LEVELS[:-1])
            ranked.setdefault(key, []).append((diff**2).mean(1))
    w = draws(len(test))
    scores, boot = {}, {}
    for key, parts in errors.items():
        err = np.column_stack(parts)
        boot[key] = (w @ (err**2) - (w @ err)**2).mean(1) * len(test)/(len(test)-1)
        scores[key] = {"individual_mse": float(err.var(0, ddof=1).mean()),
                       "raw_mse": float((err**2).mean())}
    for key, out in scores.items():
        for ref in ("field", "no_person", "raw_points"):
            out["gain_over_"+ref] = {
                "mean": scores[ref]["individual_mse"] - out["individual_mse"],
                "ci95": np.quantile(boot[ref]-boot[key], [.025, .975]).tolist()}
    losses = {k: np.mean(v, axis=0) for k, v in ranked.items()}
    for k, loss in losses.items():
        scores[k]["rps"] = float(loss.mean())
        scores[k]["rps_gain_over_field"] = interval(losses["field"] - loss)
        scores[k]["rps_gain_over_no_person"] = interval(losses["no_person"] - loss)
    return {"test_people": len(test), "reference_people": len(train), "scores": scores,
            "domains": domains, "rule_coefficients": weights, "sign_disagreements": disagreements(errors, masks)}


if __name__ == "__main__":
    result = study(*proxy())
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for key, record in result["scores"].items():
        print(key, record)
