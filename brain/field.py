"""Repeated interventions: separate portable variation, context, and noise.

All array inputs have the same axes: person, domain, independent exemplar,
contrast. The feature coordinates are specified by the experimental manipulations;
the reusable linear combinations are learned from human covariance.
"""
from dataclasses import dataclass

import numpy as np


def psd(matrix):
    v, q = np.linalg.eigh((matrix + matrix.T)/2)
    return (q * np.maximum(0, v)) @ q.T


@dataclass
class Field:
    mean: np.ndarray
    shared: np.ndarray
    local: np.ndarray
    noise: np.ndarray

    @classmethod
    def fit(cls, effects):
        z = np.asarray(effects, float)
        n,d,r,k = z.shape
        if n < 2 or d < 2 or r < 2 or not np.isfinite(z).all():
            raise ValueError("Need complete responses, multiple people, settings and replicates")
        mu = z.mean(0)
        x = z - mu
        # Independent exemplars across *different* settings support transfer.
        # Same-setting repetitions also have stable context-specific effects.
        # Equal-exemplar products include noise and must not support transfer.
        def moment(a):
            a = a.reshape(-1,k)
            return a.T @ a / (n-1)
        total = moment(x) / (d*r)
        stable = (moment(x.sum(2)) - moment(x)) / (d*r*(r-1))
        # Exclude pairs with the same replicate index: wording, order or
        # occasion effects may be shared across domains on one occasion.
        cross = (moment(x.sum((1,2))) - moment(x.sum(2)) - moment(x.sum(1))
                 + moment(x)) / (d*(d-1)*r*(r-1))
        return cls(mu, psd(cross), psd(stable-cross),
                   psd(total-stable) + 1e-6*np.eye(k))

    def condition(self, observations):
        """Rows are (domain, replicate, axis, measured contrast). Batch values allowed."""
        if not observations:
            return np.zeros(len(self.shared)), self.shared.copy()
        index = [tuple(row[:3]) for row in observations]
        if len(set(index)) != len(index):
            raise ValueError("Do not count the same observation twice")
        shape = self.mean.shape
        if any(not 0 <= j < shape[i] for row in index for i,j in enumerate(row)):
            raise ValueError("Unknown observation coordinate")
        d,r,k = np.asarray(index, int).T
        same = d[:,None] == d
        rep = r[:,None] == r
        w = np.ix_(k,k)
        cov = self.shared[w] + same * (self.local[w] + rep*self.noise[w])
        residual = np.stack([row[3] for row in observations], axis=-1) - self.mean[d,r,k]
        if not np.isfinite(residual).all():
            raise ValueError("Cannot condition on a missing contrast")
        coeff = np.linalg.solve(cov, self.shared[k])
        return residual @ coeff, psd(self.shared-self.shared[:,k] @ coeff)

    def next_probe(self, observations, pool, relevance=None):
        """Minimize expected squared error of *new-setting* effects.

        Conditional covariance is answer-independent in this model. Never claim
        that its planned order adapts to the numerical value of an answer.
        """
        _, current = self.condition(observations)
        weights = np.ones(len(current)) if relevance is None else np.asarray(relevance)
        existing = {tuple(row[:3]) for row in observations}
        choices = []
        for key in pool:
            if tuple(key) in existing:
                continue
            _, after = self.condition([*observations, (*key, float(self.mean[tuple(key)]))])
            choices.append((float(weights @ np.diag(current-after)), tuple(key)))
        return max(choices, default=(0., None))

    def export(self, observations, names):
        """A model-independent estimate of deviations from item baselines."""
        effect, cov = self.condition(observations)
        if len(names) != len(self.shared) or effect.ndim != 1:
            raise ValueError("Provide one person and a name per axis")
        return {"axes": list(names), "mean_shift": effect.tolist(),
                "posterior_covariance": cov.tolist(),
                "unseen_context_covariance": (cov + self.local).tolist(),
                "observed_contrasts": len(observations)}
