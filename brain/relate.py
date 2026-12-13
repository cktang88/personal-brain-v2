"""Calibrated semantic covariance: learn how one person generalizes, from very few answers.

A person's answers to different questions co-vary because the questions draw on
shared values, traits and response habits. If we knew the correlation between
every interview question and every new question, predicting a person would be
exact Gaussian conditioning on their answers. Three sources of knowledge are
combined:

1. **Language-model relational priors (questions only).** A frontier model reads
   pairs of question wordings and estimates how answers to them correlate among
   adults. No person's data is ever sent: cost scales with questions, not people.
2. **Human calibration.** On questions outside the target set, the true
   correlations are measured in a reference cohort. A small model maps the
   language model's estimates (and the wording prior) onto true correlations,
   correcting systematic distortions such as the shared positive correlation
   that general agreement tendency adds to every pair.
3. **Empirical interview structure.** Correlations among the interview questions
   themselves, and their means and spreads, come straight from the cohort.

A person is then predicted by conditioning on whatever subset of questions they
answered, and the next question is the one that most reduces the remaining
predictive variance of the targets.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np

from . import llm

LINK_SYSTEM = """You are an expert survey methodologist and personality psychologist.
You estimate how answers to survey statements correlate across a large, diverse sample of US \
adults, using everything you know about values, personality, politics and response styles.

You receive one TARGET statement and a numbered list of OTHER statements, each with its answer \
scale. For each other statement, estimate the Pearson correlation between people's raw ratings \
of it and their raw ratings of the target. Realistic survey correlations are usually small: most \
pairs fall between -0.15 and 0.15, related pairs between 0.2 and 0.5, and only near-duplicates \
exceed 0.6. Keep in mind that people who agree with many statements in general produce small \
positive correlations between unrelated agree/disagree items.

Reply with a single JSON object mapping each id to a number with two decimals, \
e.g. {"s1": 0.12, "s2": -0.05}. No other text."""


def _describe(text: str, block: str) -> str:
    return f"{text} [{llm._scale(block)}]"


def link_prompt(target, sources) -> str:
    lines = [f"TARGET: {_describe(*target)}", "", "OTHER STATEMENTS"]
    lines += [f"s{i}: {_describe(*s)}" for i, s in enumerate(sources, 1)]
    return "\n".join(lines)


_PAIR = re.compile(r'"?(s\d+)"?\s*:\s*(-?\d*\.?\d+)')


def parse_links(text: str, count: int) -> np.ndarray:
    out = np.full(count, np.nan)
    for key, value in _PAIR.findall(text):
        j = int(key[1:]) - 1
        if 0 <= j < count:
            out[j] = float(value)
    return np.clip(out, -0.95, 0.95)


def elicit(model: str, sources, targets, workers: int = 6, seed: int = 0) -> np.ndarray:
    """Language-model correlation estimates, sources x targets. One call per target."""
    from concurrent.futures import ThreadPoolExecutor

    def one(target):
        text = llm.complete(model, LINK_SYSTEM, link_prompt(target, sources), 0.0,
                            max_tokens=3000, seed=seed)
        return parse_links(text, len(sources))

    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(one, targets)), axis=1)


# --------------------------------------------------------------------------- statistics


def standardize(answers: np.ndarray):
    """Means, SDs and the standardized matrix (missing -> 0) of a reference cohort."""
    mu = np.nanmean(answers, axis=0)
    sd = np.nanstd(answers, axis=0).clip(0.05)
    return mu, sd, np.nan_to_num((answers - mu) / sd)


def correlation(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Correlation from standardized, zero-filled matrices (pairwise-available scaling)."""
    b = a if b is None else b
    c = a.T @ b / len(a)
    return c / np.sqrt(np.diag(a.T @ a / len(a)))[:, None] / np.sqrt(np.diag(b.T @ b / len(b)))[None]


def _features(r: np.ndarray, prior_s: np.ndarray, prior_t: np.ndarray) -> np.ndarray:
    """Pair features for calibration: the estimate, its square-signed form, and priors."""
    ps, pt = np.broadcast_arrays((prior_s - 3)[:, None], (prior_t - 3)[None, :])
    return np.stack([np.ones_like(r), r, np.sign(r) * r**2, ps * pt, np.abs(ps) + np.abs(pt)],
                    axis=-1)


@dataclass
class Calibration:
    """Map language-model correlation estimates onto human correlations."""

    weights: np.ndarray
    sd_weights: np.ndarray

    @classmethod
    def fit(cls, r_llm, r_true, prior_s, prior_t, sd_true, penalty=1.0):
        x = _features(r_llm, prior_s, prior_t).reshape(-1, 5)
        y = r_true.ravel()
        ok = np.isfinite(x).all(1) & np.isfinite(y)
        x, y = x[ok], y[ok]
        w = np.linalg.solve(x.T @ x + penalty * np.diag([0, 1, 1, 1, 1]), x.T @ y)
        s = _sd_features(prior_t)
        sw = np.linalg.lstsq(s, sd_true, rcond=None)[0]
        return cls(w, sw)

    def links(self, r_llm, prior_s, prior_t) -> np.ndarray:
        r = _features(np.nan_to_num(r_llm), prior_s, prior_t) @ self.weights
        return np.clip(r, -0.9, 0.9)

    def spread(self, prior_t) -> np.ndarray:
        return (_sd_features(prior_t) @ self.sd_weights).clip(0.3, 2.0)


def _sd_features(prior):
    d = np.asarray(prior) - 3
    return np.stack([np.ones_like(d), np.abs(d), d**2], axis=1)


@dataclass
class Covariance:
    """Everything needed to condition on a person's answers. Indices are local."""

    mean_s: np.ndarray  # interview question means (cohort)
    sd_s: np.ndarray  # interview question SDs (cohort)
    r_ss: np.ndarray  # interview x interview correlations (cohort)
    r_st: np.ndarray  # interview x target correlations (calibrated estimates)
    prior_t: np.ndarray  # target means (wording prior)
    sd_t: np.ndarray  # target SDs (calibrated)
    noise: float = 0.3

    def predict(self, asked, answers) -> np.ndarray:
        """Posterior mean of every target given answers to ``asked`` (NaN = skipped)."""
        asked = np.asarray(asked, int)
        a = np.atleast_2d(np.asarray(answers, float))
        z = np.nan_to_num((a - self.mean_s[asked]) / self.sd_s[asked])
        out = np.empty((len(a), len(self.prior_t)))
        masks = np.isfinite(a)
        for mask in np.unique(masks, axis=0):
            rows = (masks == mask).all(1)
            j = asked[mask]
            if not len(j):
                out[rows] = self.prior_t
                continue
            k = self.r_ss[np.ix_(j, j)] + self.noise * np.eye(len(j))
            w = np.linalg.solve(k, self.r_st[j])
            out[rows] = self.prior_t + (z[rows][:, mask] @ w) * self.sd_t
        return np.clip(out, 1.0, 5.0)

    def plan(self, budget: int, weights=None) -> np.ndarray:
        """Greedy order that most reduces summed predictive variance of the targets."""
        p = len(self.mean_s)
        cov_ss = self.r_ss + self.noise * np.eye(p)
        cov_st = self.r_st * (self.sd_t if weights is None else self.sd_t * weights)
        order = []
        for _ in range(min(budget, p)):
            gain = (cov_st**2).sum(1) / np.diag(cov_ss).clip(1e-9)
            gain[order] = -np.inf
            j = int(gain.argmax())
            order.append(j)
            col_s = cov_ss[:, j : j + 1] / np.sqrt(cov_ss[j, j])
            col_t = cov_st[j : j + 1] / np.sqrt(cov_ss[j, j])
            cov_st = cov_st - col_s @ col_t
            cov_ss = cov_ss - col_s @ col_s.T
        return np.array(order)


def save_links(path, r, sources, targets, model):
    with open(path, "w") as handle:
        json.dump({"model": model, "sources": list(sources), "targets": list(targets),
                   "r": np.round(r, 3).tolist()}, handle)


def read_links(path):
    with open(path) as handle:
        d = json.load(handle)
    return np.array(d["r"], float), d["sources"], d["targets"], d["model"]
