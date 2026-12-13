"""Condition person-by-item response functions on sparse, incremental observations.

A :class:`Task` holds everything a predictor may use: reference people's answers
to the *source* (interview) questions, a baseline for each *target* question,
and frozen annotations of every question's wording. Fitting never sees
evaluation people. Targets are either measured in an independent cohort
(``known``) or described only by their wording (``new``).

Predictors are named ``"<family>"`` or ``"<family>:<argument>"``, for example
``"ridge:0.35"`` or ``"knn:40"``. Each family is a function registered with
:func:`predictor`; call :func:`methods` for the list. Every predictor returns a
*shift* from the target baseline. :meth:`Task.predict` adds it to the baseline,
zeroes the shift for people with no answers and clips to the 1–5 scale.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.spatial.distance import cdist

from .encode import vectors

__all__ = [
    "Task",
    "center",
    "fit",
    "kernel",
    "methods",
    "predictor",
    "regression",
    "solve",
    "unit",
]

# Item kernels: a constant term lets people differ in overall agreement even
# when a target has no close source analogue.
KERNEL_OFFSET = 0.25
# Weight of the wording prior position in the "anchored" kernel.
ANCHOR_LOADING = 0.35
# Ridge noise when projecting reference answers onto unseen targets.
PROXY_NOISE = 1.0
# Scale of the |answer - 3| extremity channel in the "curved"/"joint" models.
EXTREMITY = 0.45


# --------------------------------------------------------------------------- algebra


def unit(x: np.ndarray) -> np.ndarray:
    """Scale each row to unit Euclidean norm (zero rows stay zero)."""
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def center(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column means and the centered matrix, with missing answers set to zero."""
    mu = np.nanmean(x, axis=0)
    if not np.isfinite(mu).all():
        raise ValueError("A reference question has no answers")
    return mu, np.nan_to_num(x - mu)


def solve(a: np.ndarray, b: np.ndarray, noise: float) -> np.ndarray:
    """Solve ``(a + noise * I) x = b``."""
    return np.linalg.solve(a + noise * np.eye(len(a)), b)


def regression(x: np.ndarray, y: np.ndarray, q: np.ndarray, penalty: float) -> np.ndarray:
    """Ridge regression of ``y`` on ``x`` (moments per person), applied to rows ``q``."""
    return q @ solve(x.T @ x / len(x), x.T @ y / len(x), penalty)


def kernel(features: np.ndarray, kind: str) -> np.ndarray:
    """Similarity between questions from their annotations.

    ``"style"`` ignores content entirely, so every pair of questions is equally
    similar. Any other kind uses cosine similarity of the feature vectors.
    """
    z = np.zeros_like(features[:, :1]) if kind == "style" else unit(features)
    return KERNEL_OFFSET + z @ z.T


# --------------------------------------------------------------------------- registry

Predictor = Callable[["Task", np.ndarray, np.ndarray, str], np.ndarray]
_REGISTRY: dict[str, tuple[Predictor, str]] = {}


def predictor(name: str) -> Callable[[Predictor], Predictor]:
    """Register ``fn(task, obs, answers, argument) -> shift`` under ``name``."""

    def register(fn: Predictor) -> Predictor:
        doc = (fn.__doc__ or "").strip().splitlines()
        _REGISTRY[name] = (fn, doc[0] if doc else "")
        return fn

    return register


def methods() -> dict[str, str]:
    """Registered predictor families and a one-line description of each."""
    return {"prior": "The target baseline, ignoring every answer."} | {
        k: v[1] for k, v in _REGISTRY.items()
    }


# --------------------------------------------------------------------------- task


@dataclass
class Task:
    """Inputs to a fitted predictor, with all indices local to source or target."""

    bank: np.ndarray  # uncentered responses on source questions
    base: np.ndarray  # target marginal, or blind prior
    labeled: np.ndarray | None  # target residuals on reference people, if permitted
    axes: np.ndarray  # signed concepts, sources followed by targets
    text: np.ndarray  # frozen sentence embeddings, in the same order
    guesses: np.ndarray  # source and target wording-only priors

    def __post_init__(self):
        self.mu, self.x = center(self.bank)
        self.n, self.p = self.x.shape
        self.gram = {
            k: kernel(f, k)
            for k, f in (("text", self.text), ("signed", self.axes), ("style", self.axes))
        }
        # An intercept and prior position let people differ in agreement and
        # extremity even when the target concept has no close source analogue.
        self.gram["anchored"] = self.gram["signed"] + ANCHOR_LOADING * np.outer(
            self.guesses - 3, self.guesses - 3
        )
        # Each reference person's implied answers to the targets, projected from
        # their source answers through an item kernel. No target labels used.
        self.proxy = {k: self._project(g, PROXY_NOISE) for k, g in self.gram.items()}
        self.y = self.labeled if self.labeled is not None else self.proxy["anchored"]

    def _project(self, g: np.ndarray, noise: float) -> np.ndarray:
        return self.x @ solve(g[: self.p, : self.p], g[: self.p, self.p :], noise)

    @property
    def targets(self) -> int:
        """Number of target questions."""
        return len(self.base)

    def tune_proxy(self, noise=2.0, loading=0.35, empirical=True, signed=True) -> Task:
        """Adjust the semantic projection without fitting on any target responses."""
        if self.labeled is not None:
            raise ValueError("Proxy settings apply to new questions only")
        m = (np.r_[self.mu, self.base] if empirical else self.guesses) - 3
        g = self.gram["signed" if signed else "style"] + loading * np.outer(m, m)
        self.y = self._project(g, noise)
        self.__dict__.pop("filtered", None)
        return self

    def residual(self, obs, answers) -> np.ndarray:
        """Missing answers give zero evidence at the reference mean."""
        return np.nan_to_num(answers - self.mu[obs])

    def predict(self, obs, answers, method: str) -> np.ndarray:
        """Forecast every target for each row of ``answers``.

        ``obs`` lists the source indices that were asked, ``answers`` has one row
        per person and one 1–5 column per entry of ``obs`` (NaN if skipped).
        """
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
        family, _, arg = method.partition(":")
        if family not in _REGISTRY:
            raise ValueError(f"Unknown method {method!r}. Known: {', '.join(methods())}")
        delta = _REGISTRY[family][0](self, obs, answers, arg)
        delta[~np.isfinite(answers).any(1)] = 0.0
        return np.clip(self.base + delta, 1.0, 5.0)

    @cached_property
    def filtered(self) -> np.ndarray:
        """Target directions shrunk by how reproducibly the source bank predicts them."""
        u, s, v = np.linalg.svd(self.y, full_matrices=False)
        # Under independent sources the expected empirical squared correlation
        # with one unit-norm direction is 1/(n-1). Filter each target direction
        # according to excess association with the whole bank, not this prefix.
        strength = np.mean((u.T @ unit(self.x.T).T) ** 2, axis=1)
        keep = np.maximum(0.0, 1.0 - 1.0 / ((self.n - 1) * strength.clip(1e-10)))
        return (u * (s * keep)) @ v

    def proposed(self, obs, answers, method: str) -> np.ndarray:
        """The selected family of models: ridge with optional extremity channel."""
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
        x, q = np.c_[x, EXTREMITY * a], np.c_[q, EXTREMITY * b]
        y = self.y if mode == "curved" else self.filtered
        if mode == "broken":
            # Ablate sign/content while preserving priors and scale use.
            y = self.proxy["style"]
        return regression(x, y, q, penalty)


_PROPOSED = {
    "filtered": "Ridge onto target directions filtered for reproducible association.",
    "curved": "Ridge with an extra |answer - 3| channel, onto the proxy targets.",
    "joint": "Ridge with an extremity channel, onto filtered target directions.",
    "broken": "Ablation: extremity ridge onto content-free (style) targets.",
}


# --------------------------------------------------------------------------- predictors


@predictor("personal")
def _personal(task: Task, obs, answers, arg):
    """No other participants: the person's own kernel ridge over item annotations."""
    # Relative to a wording-only prior. ``arg`` names the item kernel.
    g = task.gram[arg]
    return np.nan_to_num(answers - task.guesses[obs]) @ solve(
        g[np.ix_(obs, obs)], g[obs, task.p :], 2.0
    )


def _style_stats(a: np.ndarray) -> np.ndarray:
    a = np.where(np.isfinite(a).any(1, keepdims=True), a, 3.0)
    return np.stack(
        [np.nanmean(a, axis=1), np.nanstd(a, axis=1), np.nanmean(np.abs(a - 3), axis=1)], axis=1
    )


@predictor("style")
def _style(task: Task, obs, answers, arg):
    """Transfer scale use (mean, spread, extremity) without item identities."""
    a, h = _style_stats(task.bank[:, obs]), _style_stats(answers)
    return regression(a - a.mean(0), task.y, h - a.mean(0), 0.002)


@predictor("knn")
def _knn(task: Task, obs, answers, arg):
    """Average the targets of the k nearest reference people."""
    k = int(arg)
    d = cdist(task.residual(obs, answers), task.x[:, obs], metric="sqeuclidean")
    return task.y[np.argpartition(d, k, axis=1)[:, :k]].mean(1)


@predictor("ridge")
def _ridge(task: Task, obs, answers, arg):
    """Ridge regression from centered answers to targets (penalty = arg)."""
    return regression(task.x[:, obs], task.y, task.residual(obs, answers), float(arg))


@predictor("lowrank")
def _lowrank(task: Task, obs, answers, arg):
    """Ridge on the top-``arg`` principal components of the answered questions."""
    x = task.x[:, obs]
    _, v = np.linalg.eigh(x.T @ x)
    v = v[:, -int(arg) :]
    return regression(x @ v, task.y, task.residual(obs, answers) @ v, 0.1)


@predictor("rbf")
def _rbf(task: Task, obs, answers, arg):
    """Nonlinear kernel ridge regression over people (RBF kernel, noise = arg)."""
    x, q = task.x[:, obs], task.residual(obs, answers)
    s = max(1e-5, np.sum(x**2) * 4 / task.n)
    k = np.exp(-cdist(x, x, "sqeuclidean") / s)
    test = np.exp(-cdist(q, x, "sqeuclidean") / s)
    return test @ solve(k, task.y, float(arg))


@predictor("transfer")
def _transfer(task: Task, obs, answers, arg):
    """Ridge onto a fixed semantic projection (``arg`` names the item kernel)."""
    return regression(task.x[:, obs], task.proxy[arg], task.residual(obs, answers), 0.4)


def _proposed(family: str) -> Predictor:
    def run(task: Task, obs, answers, arg):
        return task.proposed(obs, answers, f"{family}:{arg}")

    return run


for _family, _doc in _PROPOSED.items():
    _REGISTRY[_family] = (_proposed(_family), _doc)


# --------------------------------------------------------------------------- fitting


def fit(panel, targets, known: bool, source=None) -> Task:
    """Build a :class:`Task` for ``targets`` from the panel's fitting cohort.

    For unseen questions (``known=False``) the reference cohort's target answers
    are never accessed: the baseline is the wording prior.
    """
    source = panel.columns("source") if source is None else np.asarray(source)
    if len(np.intersect1d(source, targets)):
        raise ValueError("Source and target overlap")
    ix = np.r_[source, targets]
    features = panel.semantics().iloc[ix]
    prior = features.prior.to_numpy(float)
    train = panel.people("fit")
    bank = panel.answers[np.ix_(train, source)]
    base, y = (
        center(panel.answers[np.ix_(train, targets)]) if known else (prior[len(source) :], None)
    )
    return Task(
        bank,
        base,
        y,
        features.drop(columns="prior").to_numpy(float),
        vectors(panel)[ix],
        prior,
    )
