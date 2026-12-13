"""Estimate what changes when two people apply their rules to identical options.

A semantic interpreter supplies ratings of the options. No interpreter sees which
criterion belongs to the person being predicted. This module uses only numbers.
"""
from dataclasses import dataclass

import numpy as np


def center(x):
    x = np.asarray(x, float)
    return x - x.mean(axis=0)


@dataclass(frozen=True)
class Assessment:
    quality: np.ndarray
    own: np.ndarray
    foil: np.ndarray

    def __post_init__(self):
        for field, low, high in (("quality", 1, 100), ("own", -2, 2), ("foil", -2, 2)):
            v = np.array(getattr(self, field), dtype=float, copy=True)
            if (v.ndim != 1 or not len(v) or v.shape != np.shape(self.quality) or
                    not np.all((low <= v) & (v <= high))):
                raise ValueError(f"Expected matching finite {field} scores in [{low},{high}]")
            v.setflags(write=False)
            object.__setattr__(self, field, v)

    def swapped(self):
        return Assessment(self.quality, self.foil, self.own)

    def matrix(self):
        return center(np.column_stack((self.quality / 25, (self.own + self.foil) / 2,
                                       (self.own - self.foil) / 2)))

    def conflict(self):
        i, j = np.triu_indices(len(self.quality), 1)
        a, b = self.own, self.foil
        use = (a[i] - a[j]) * (b[i] - b[j]) < 0
        return i[use], j[use]


def regress(designs, labels, penalty):
    """One unit of weight per decision, whatever the number of alternatives."""
    prior = np.asarray(penalty, float)
    if prior.ndim != 1 or not np.all(np.isfinite(prior) & (prior > 0)):
        raise ValueError("Use one positive penalty per feature")
    h, b = np.diag(prior), np.zeros(len(prior))
    for design, target in zip(designs, labels, strict=True):
        x, y = center(design), center(target)
        if (y.ndim != 1 or not len(y) or x.shape != (len(y), len(b)) or
                not np.isfinite(y).all() or not np.isfinite(x).all()):
            raise ValueError("Invalid decision or ratings")
        h += x.T @ x / len(y)
        b += x.T @ y / len(y)
    return np.linalg.solve(h, b)


@dataclass(frozen=True)
class Contrast:
    quality: float
    common: float
    personal: float

    @classmethod
    def fit(cls, assessments, labels):
        return cls(*regress((a.matrix() for a in assessments), labels, (1, 1, 4)))

    def forecast(self, assessment):
        """Relative predictions, in human rating units. The level is unidentified."""
        return assessment.matrix() @ [self.quality, self.common, self.personal]

    def personal_effect(self, assessment):
        """Half the difference when assigning the other person's rule instead."""
        return assessment.matrix()[:, 2] * self.personal

    def evidence(self, history):
        """Discount idiosyncratic evidence supported by very few comparisons.

        Learn whether the person historically rewarded quality, shared criteria,
        and the distinguishing criterion, after accounting for the generic fit.
        The history can contain any number of judgments on different option sets.
        """
        cross, norm = np.zeros(3), np.zeros(3)
        for past, scores in history:
            x, y = past.matrix(), center(scores)
            if y.shape != (len(x),) or not np.isfinite(y).all():
                raise ValueError("One observed score per previous alternative is required")
            residual = (y - x[:, :2] @ [self.quality, self.common]) / 25
            cross += x.T @ residual / len(x)
            norm += np.mean(x**2, axis=0)
        return cross / (1 + norm)
