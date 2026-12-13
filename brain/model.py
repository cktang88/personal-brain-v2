"""Condition person-by-item response functions on sparse, incremental observations.

Model fitting does not accept evaluation people. Targets are either measured in an
independent cohort (known) or constructed solely from their descriptions (new).
"""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.spatial.distance import cdist

from .encode import vectors


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def center(x):
    mu = np.nanmean(x, axis=0)
    if not np.isfinite(mu).all():
        raise ValueError("A reference question has no answers")
    return mu, np.nan_to_num(x - mu)


def solve(a, b, noise):
    return np.linalg.solve(a + noise * np.eye(len(a)), b)


def regression(x, y, q, penalty):
    return q @ solve(x.T @ x / len(x), x.T @ y / len(x), penalty)


def kernel(features, kind):
    if kind == "style":
        z = np.zeros_like(features[:, :1])
    else:
        z = unit(features)
    return 0.25 + z @ z.T


@dataclass
class Task:
    """Inputs to a fitted predictor, with all indices local to source or target."""
    bank: np.ndarray                 # uncentered responses on source questions
    base: np.ndarray                 # target marginal, or blind prior
    labeled: np.ndarray | None       # target residuals on reference people, if permitted
    axes: np.ndarray                 # signed concepts, sources followed by targets
    text: np.ndarray                 # frozen sentence embeddings, in the same order
    guesses: np.ndarray              # source and target wording-only priors

    def __post_init__(self):
        self.mu, self.x = center(self.bank)
        self.n, self.p = self.x.shape
        self.gram = {k: kernel(f, k) for k, f in
                     (("text", self.text), ("signed", self.axes), ("style", self.axes))}
        # An intercept and prior position let people differ in agreement and
        # extremity even when the target concept has no close source analogue.
        self.gram["anchored"] = self.gram["signed"] + 0.35 * np.outer(
            self.guesses - 3, self.guesses - 3)
        self.proxy = {k: self.x @ solve(g[:self.p, :self.p], g[:self.p, self.p:], 1.)
                      for k, g in self.gram.items()}
        self.y = self.labeled if self.labeled is not None else self.proxy["anchored"]

    def tune_proxy(self, noise=2., loading=.35, empirical=True, signed=True):
        """Adjust the semantic projection without fitting on any target responses."""
        if self.labeled is not None:
            raise ValueError("Proxy settings apply to new questions only")
        m = (np.r_[self.mu, self.base] if empirical else self.guesses) - 3
        g = self.gram["signed" if signed else "style"] + loading * np.outer(m, m)
        self.y = self.x @ solve(g[:self.p, :self.p], g[:self.p, self.p:], noise)
        self.__dict__.pop("filtered", None)
        return self

    def residual(self, obs, answers):
        """Missing answers give zero evidence at the reference mean."""
        return np.nan_to_num(answers - self.mu[obs])

    def predict(self, obs, answers, method):
        obs = np.asarray(obs, dtype=int)
        answers = np.asarray(answers, dtype=float)
        if answers.ndim != 2 or answers.shape[1] != len(obs):
            raise ValueError("Expected one column per observation")
        if len(set(obs)) != len(obs) or np.any((obs < 0) | (obs >= self.p)):
            raise ValueError("Invalid source indices")
        if np.any((answers < 1) | (answers > 5)):
            raise ValueError("Responses must be within [1, 5]")
        if not len(obs) or method == "prior":
            return np.broadcast_to(self.base, (len(answers), len(self.base))).copy()
        x, q = self.x[:, obs], self.residual(obs, answers)
        group, _, arg = method.partition(":")
        if group == "personal":
            # No other participants. A person's own nonlinear ridge function
            # over item descriptions, relative to a wording-only prior.
            g = self.gram[arg]
            delta = np.nan_to_num(answers - self.guesses[obs]) @ solve(
                g[np.ix_(obs, obs)], g[obs, self.p:], 2.)
        elif group == "style":
            # Transfer scale use without knowing which answers went with which items.
            def stats(a):
                a = np.where(np.isfinite(a).any(1, keepdims=True), a, 3.)
                return np.stack([np.nanmean(a, axis=1), np.nanstd(a, axis=1),
                                 np.nanmean(np.abs(a - 3), axis=1)], axis=1)
            a, h = stats(self.bank[:, obs]), stats(answers)
            delta = regression(a - a.mean(0), self.y, h - a.mean(0), .002)
        elif group == "knn":
            k = int(arg)
            d = cdist(q, x, metric="sqeuclidean")
            delta = self.y[np.argpartition(d, k, axis=1)[:, :k]].mean(1)
        elif group == "ridge":
            delta = regression(x, self.y, q, float(arg))
        elif group == "lowrank":
            _, v = np.linalg.eigh(x.T @ x)
            v = v[:, -int(arg):]
            delta = regression(x @ v, self.y, q @ v, .1)
        elif group == "rbf":
            # A nonlinear kernel ridge regression baseline.
            s = max(1e-5, np.sum(x ** 2) * 4 / self.n)
            k = np.exp(-cdist(x, x, "sqeuclidean") / s)
            test = np.exp(-cdist(q, x, "sqeuclidean") / s)
            delta = test @ solve(k, self.y, float(arg))
        elif group == "transfer":
            delta = regression(x, self.proxy[arg], q, .4)
        else:
            delta = self.proposed(obs, answers, method)
        delta[~np.isfinite(answers).any(1)] = 0.
        return np.clip(self.base + delta, 1., 5.)

    @cached_property
    def filtered(self):
        # Estimate how much of each target direction is reproducibly related to
        # ANY source question. Compute left singular vectors for response axes.
        u, s, v = np.linalg.svd(self.y, full_matrices=False)
        # Under independent sources the expected empirical squared correlation
        # with one unit-norm direction is 1/(n-1). Filter each target direction
        # according to excess association with the whole bank, not this prefix.
        strength = np.mean((u.T @ unit(self.x.T).T) ** 2, axis=1)
        keep = np.maximum(0., 1. - 1. / ((self.n - 1) * strength.clip(1e-10)))
        return (u * (s * keep)) @ v

    def proposed(self, obs, answers, method):
        mode, value = method.split(":")
        penalty = float(value)
        x, q = self.x[:, obs], self.residual(obs, answers)
        if mode == "filtered":
            return regression(x, self.filtered, q, penalty)
        if mode not in ("curved", "joint", "broken"):
            raise ValueError(mode)
        # Include a second observation channel, the distance from neutral on
        # each answer. The per-channel penalties differ to avoid doubling noise.
        a = np.abs(self.bank[:, obs] - 3)
        mu, a = center(a)
        b = np.nan_to_num(np.abs(answers - 3) - mu)
        x, q = np.c_[x, .45 * a], np.c_[q, .45 * b]
        y = self.y if mode == "curved" else self.filtered
        if mode == "broken":
            # Ablate sign/content while preserving priors and scale use.
            y = self.proxy["style"]
        return regression(x, y, q, penalty)


def fit(panel, targets, known, source=None):
    """For unseen questions, never access the reference cohort's target answers."""
    source = panel.columns("source") if source is None else np.asarray(source)
    if len(np.intersect1d(source, targets)):
        raise ValueError("Source and target overlap")
    ix = np.r_[source, targets]
    features = panel.semantics().iloc[ix]
    prior = features.prior.to_numpy(float)
    train = panel.people("fit")
    bank = panel.answers[np.ix_(train, source)]
    base, y = (center(panel.answers[np.ix_(train, targets)]) if known
               else (prior[len(source):], None))
    return Task(bank, base, y, features.drop(columns="prior").to_numpy(float),
                vectors(panel)[ix], prior)
