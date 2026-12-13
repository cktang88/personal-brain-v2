"""Estimate transfer from multiple sources using between-person moments."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor

from .panel import DEV, FIT, GROUPS, LEVELS

DEMOGRAPHICS = ["party", "other"]
SURVEYS = ["values", "green", "traits", "style"]
HUMAN = DEMOGRAPHICS + SURVEYS


def rps(prediction, y):
    """Per-person, per-item ranked probability score divided by number of thresholds."""
    return np.square(prediction - y).sum(axis=-1) / (LEVELS - 1)


def valid(p):
    """Monotone rearrangement of survival functions, zero at and past the last level."""
    result = np.clip(p, 0, 1)
    result *= np.arange(1, LEVELS.max()) < LEVELS[:, None]
    return np.sort(result, axis=-1)[..., ::-1]


def kernel(x, n_fit=FIT):
    """Center on the fit sample and scale the average training diagonal to one."""
    z = x - x[:n_fit].mean(axis=0)
    scale = np.square(z[:n_fit]).sum(1).mean()
    if scale < 1e-14:
        return np.zeros((len(x), n_fit))
    return (z @ z[:n_fit].T) / scale


def moments(kernels, y):
    """Compute covariance components with no self-pairs.

    For target family b estimate similarity Y_b Y_b' from a positive sum of
    source kernels. Removing diagonal terms prevents the fit from rewarding
    a source solely because two copies of the same person are identical.
    """
    n_fit = next(iter(kernels.values())).shape[1]
    tri = np.triu_indices(n_fit, k=1)
    off_diag = np.stack([kernels[v][tri] for v in kernels])
    gram = off_diag @ off_diag.T
    rhs = {}
    for group, sl in GROUPS.items():
        target = kernel(y[:n_fit, sl].reshape(n_fit, -1), n_fit)
        rhs[group] = off_diag @ target[tri]
    return gram, rhs, list(kernels)


def mixture(stats, group, selected):
    """Solve NNLS using sufficient statistics of the cohort's unordered pairs."""
    gram, rhs, names = stats
    idx = [names.index(name) for name in selected]
    normal = gram[np.ix_(idx, idx)]
    # Small jitter in case two views share identical predictions.
    L = np.linalg.cholesky(normal + np.eye(len(idx)) * 1e-9)
    target = solve_triangular(L, rhs[group][idx], lower=True)
    w = nnls(L.T, target)[0]
    return dict(zip(selected, w.tolist()))


def project(k, y, alphas):
    """Multi-output ridge in probability space for one common source kernel."""
    n_fit = k.shape[1]
    y_fit = y[:n_fit].reshape(n_fit, -1)
    mean = y_fit.mean(axis=0)
    train = k[:n_fit].copy()
    for alpha in alphas:
        train.flat[::n_fit + 1] = k[:n_fit].diagonal() + alpha
        beta = cho_solve(cho_factor(train), y_fit - mean)
        pred = k[n_fit:] @ beta + mean
        yield pred.reshape(-1, *y.shape[1:])


def residual_views(views, n_fit=FIT):
    """Remove linear duplication of party and rating habits from the remaining views."""
    parts = {name: x - x[:n_fit].mean(axis=0) for name, x in views.items()}
    adjusted = {}
    for name, x in parts.items():
        if name == "party":
            adjusted[name] = x
            continue
        anchors = ["party"] if name == "style" else ["party", "style"]
        z = np.hstack([parts[a] for a in anchors])
        beta = np.linalg.lstsq(z[:n_fit], x[:n_fit], rcond=1e-9)[0]
        adjusted[name] = x - z @ beta
    return adjusted


def experiment(views, y, sim, *, trees=True, n_fit=FIT, n_dev=DEV):
    """Compare prespecified predictors and select regularization by validation RPS."""
    models = list(sim)
    sources = HUMAN + models
    preds, selected, weights = {}, {}, {}
    dev = y[n_fit:n_fit + n_dev]

    def tune(name, settings, predictions):
        losses = [rps(p[:n_dev], dev).mean() for p in predictions]
        which = int(np.argmin(losses))
        selected[name] = {"options": list(settings), "rps": losses, "best": settings[which]}
        preds[name] = predictions[which]

    def ridge(name, x):
        grid = [1, 3, 10, 30, 100, 300, 1000]
        tune(name, grid, [valid(p) for p in project(kernel(x, n_fit), y, grid)])

    preds["population"] = np.broadcast_to(y[:n_fit].mean(axis=0), y[n_fit:].shape)
    for name in models:
        preds[name] = sim[name][n_fit:]
        ridge(name + "_calibrated", views[name])
    ridge("party_only", views["party"])
    ridge("demographics", np.hstack([views[v] for v in DEMOGRAPHICS]))
    for name, subset in [("ridge_human", HUMAN), ("ridge_models", models),
                         ("ridge_all", sources)]:
        ridge(name, np.hstack([views[v] for v in subset]))

    if trees:
        x = np.hstack([views[v] for v in sources])
        leaves = [5, 20, 50]
        candidates = []
        for size in leaves:
            trees = ExtraTreesRegressor(n_estimators=160, max_features=0.33, min_samples_leaf=size,
                                        random_state=294, n_jobs=1)
            trees.fit(x[:n_fit], y[:n_fit].reshape(n_fit, -1))
            candidates.append(trees.predict(x[n_fit:]).reshape(y[n_fit:].shape))
        tune("trees_all", leaves, candidates)

    kernels = {v: kernel(views[v], n_fit) for v in sources}
    stats = moments(kernels, y)
    versions = {
        "views_models": models,
        "views_style_demographics": DEMOGRAPHICS + ["style"],
        "views_surveys": SURVEYS,
        "views_human": HUMAN,
        "views_all": sources,
    }

    def transfer(name, subset, kernels, stats):
        factors = [0.25, 0.5, 1, 2, 4, 8]
        options = [np.zeros_like(y[n_fit:]) for _ in factors]
        weights[name] = {}
        for group, sl in GROUPS.items():
            w = mixture(stats, group, subset)
            weights[name][group] = w
            k = sum(kernels[v] * w[v] for v in subset)
            noise = max(1 - sum(w.values()), 0.05)
            for option, p in zip(options, project(k, y[:, sl], np.array(factors) * noise)):
                option[:, sl] = p
        tune(name, factors, [valid(option) for option in options])

    for name, subset in versions.items():
        transfer(name, subset, kernels, stats)
    corrected = {v: kernel(x, n_fit) for v, x in residual_views(views, n_fit).items()}
    stats = moments(corrected, y)
    transfer("residual_human", HUMAN, corrected, stats)
    transfer("residual_all", sources, corrected, stats)
    return preds, selected, weights
