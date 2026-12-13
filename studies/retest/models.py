"""All fitted components see only first-occasion rows from the reference group."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from scipy.special import expit, softmax
from sklearn.model_selection import KFold

SEED = 62917
BUDGETS = (1, 3, 5, 9)


def ridge_path(x, y, z):
    """Linear, radial and null predictors with training-only feature normalization."""
    avg = np.nanmean(x, axis=0)
    scale = np.nanstd(x, axis=0)
    scale[scale < 1e-8] = 1
    x, z = [np.nan_to_num((a - avg) / scale) / np.sqrt(x.shape[1]) for a in (x, z)]
    mean = np.nanmean(y, axis=0)
    residual = np.nan_to_num(y - mean)
    yield 'mean', np.broadcast_to(mean, (len(z), len(mean)))
    for name, a, b in [('linear', x @ x.T, z @ x.T),
                       ('radial', kernel(x, x), kernel(z, x))]:
        for penalty in (0.03, 0.3, 3, 30):
            coef = solve(a + penalty * np.eye(len(a)), residual, assume_a='pos')
            yield f'{name}_{penalty}', np.clip(mean + b @ coef, .01, .99)


def kernel(x, z):
    return np.exp(x @ z.T - (x*x).sum(1)[:, None]/2 - (z*z).sum(1)[None, :]/2)


def folds(n):
    return KFold(5, shuffle=True, random_state=SEED).split(np.arange(n))


def tune(x, y):
    """Predict for held-out people and return out-of-fold forecasts for stacking."""
    n = len(y)
    oof = {}
    for fit, val in folds(n):
        for key, p in ridge_path(x[fit], y[fit], x[val]):
            oof.setdefault(key, np.empty_like(y))[val] = p
    risk = {key: np.nanmean((p-y)**2) for key, p in oof.items()}
    key = min(risk, key=risk.get)
    return dict(ridge_path(x[:n], y, x[n:]))[key], oof[key], key


def blend(a, b, y):
    """Learn a convex combination from original out-of-fold predictions."""
    delta = b[1] - a[1]
    weight = np.clip(np.nansum((y-a[1])*delta) / (np.nansum(delta**2)+1e-9), 0, 1)
    return (1-weight)*a[0] + weight*b[0], float(weight)


@dataclass
class Prior:
    likelihood: np.ndarray  # reference profile × question, Prob(chooses later)
    target: np.ndarray      # reference profile × forecast item
    mass: np.ndarray        # prior weight on each profile

    def ask(self, context, order=None, fixed=False):
        """Maximize the expected one-step Brier reduction on *other* reward sizes."""
        l, t = self.likelihood, self.target
        rows = np.arange(len(context))
        posterior = np.tile(self.mass, (len(rows), 1))
        picked = np.empty(context.shape, int)
        available = np.ones_like(context, bool)
        joint = (l[:, :, None] * t[:, None, :]).reshape(len(l), -1)
        forecasts = {}
        for i in range(context.shape[1]):
            if order is None:
                p = posterior @ l
                cov = (posterior @ joint).reshape(len(rows), l.shape[1], t.shape[1])
                cov -= p[:, :, None] * (posterior @ t)[:, None, :]
                gain = (cov**2).mean(2) / np.maximum(p*(1-p), 1e-10)
                gain[~available] = -np.inf
                q = np.full(len(rows), gain.mean(0).argmax()) if fixed else gain.argmax(1)
            else:
                q = np.broadcast_to(order, picked.shape)[:, i]
            picked[:, i] = q
            available[rows, q] = False
            answer = context[rows, q]
            likelihood = l[:, q].T
            posterior *= np.where(answer[:, None] == 1, likelihood, 1-likelihood)
            posterior /= posterior.sum(1, keepdims=True)
            if i+1 in BUDGETS:
                forecasts[i+1] = posterior @ t
        return forecasts, picked


def empirical(context, target, error):
    return Prior(error + (1-2*error)*context, target, np.full(len(context), 1/len(context)))


def fit_empirical(context, target):
    """Tune mismatch probability by replay on unseen original-study people."""
    scores = {}
    for error in (.025, .08, .15, .25, .35):
        losses = []
        for a, b in folds(len(context)):
            p, _ = empirical(context[a], target[a], error).ask(context[b])
            losses.extend(np.mean((p[j]-target[b])**2) for j in BUDGETS)
        scores[error] = float(np.mean(losses))
    error = min(scores, key=scores.get)
    return empirical(context, target, error), error, scores


def hyperbolic(context, log_rate, small):
    """Fit a mixture over discount rates and temperatures using only small rewards."""
    grid = np.linspace(-11, 1, 81)
    probs = np.concatenate([
        .015 + .97*expit((log_rate[None, :] - grid[:, None])/temp)
        for temp in (.18, .45, 1., 2.)
    ])
    left = probs[:, small]
    ll = context @ np.log(left).T + (1-context) @ np.log1p(-left).T
    mass = np.full(len(left), 1/len(left))
    for _ in range(50):
        mass = softmax(ll + np.log(mass), axis=1).mean(0)
    return Prior(left, probs[:, ~small], mass)


def fixed_subsets(context, target, query, error):
    """Evaluate every fixed subset. The tuning set is the original cohort only.

    Enumerating binary answer patterns avoids Monte Carlo uncertainty about the
    performance of a uniformly random subset. All held-out forecasts use the
    same fitted prior as adaptive queries.
    """
    from itertools import combinations

    def table(ref, out, test, subset):
        bits = 2**np.arange(len(subset))
        # Convert the subset of each history to an integer answer pattern.
        code = (ref[:, subset] @ bits).astype(int)
        answer = (test[:, subset] @ bits).astype(int)
        patterns, inverse = np.unique(answer, return_inverse=True)
        distance = np.array([i.bit_count() for i in range(2**len(subset))])
        d = distance[patterns[:, None] ^ code[None, :]]
        weights = (error/(1-error))**d
        p = (weights @ out) / weights.sum(1, keepdims=True)
        return p[inverse]

    bank, selected, subsets = {}, {}, {}
    for size in BUDGETS:
        combos = list(combinations(range(context.shape[1]), size))
        cv_loss = np.zeros(len(combos))
        for a, b in folds(len(context)):
            for idx, items in enumerate(combos):
                p = table(context[a], target[a], context[b], items)
                cv_loss[idx] += ((p-target[b])**2).sum()
        bank[size] = [table(context, target, query, subset) for subset in combos]
        best = int(cv_loss.argmin())
        selected[size] = bank[size][best]
        subsets[size] = combos[best]
    return bank, selected, subsets
