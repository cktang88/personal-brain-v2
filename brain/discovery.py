"""Find item distinctions shared across people that the current features miss."""
from dataclasses import dataclass

import numpy as np

from .model import solve, unit


def residual_modes(features, answers, interviews, count=6):
    """All three inputs concern source items and fitting participants only.

    PRESS residuals leave each rating out of its own semantic reconstruction.
    Only structure predictable from *other*, disjoint questions is eligible.
    Cross-multiply estimates from disjoint people to suppress spurious components.
    """
    f, y, x = features, answers, interviews
    if len(f) != y.shape[1] or len(x) != len(y):
        raise ValueError("Mismatched source question or person axis")
    a = solve(f @ f.T, np.eye(len(f)), 2.)
    r = y @ (a / np.diag(a))
    # Center within each half so only differences between people contribute.
    def moments(rx, xx):
        return (rx - rx.mean(0)).T @ (xx - xx.mean(0)) / len(xx)
    a, b = (moments(r[i::2], x[i::2]) for i in (0, 1))
    g = a @ b.T
    values, vecs = np.linalg.eigh((g + g.T) / 2)
    idx = np.flatnonzero(values > 1e-10)[::-1][:count]
    v = vecs[:, idx]
    # Stable orientation solely for interpretation
    signs = np.sign(v[np.abs(v).argmax(0), np.arange(len(idx))])
    return v * signs * np.sqrt(len(v)), values[idx]


@dataclass
class Direction:
    """A reusable projection learned from language and human residuals."""
    center: np.ndarray
    weights: np.ndarray

    @classmethod
    def learn(cls, text, modes):
        center = text.mean(0)
        f = unit(text - center)
        w = f.T @ solve(f @ f.T, modes, .5)
        scale = np.sqrt(np.mean((f @ w)**2, axis=0)).clip(.01)
        return cls(center, w / scale)

    def apply(self, text):
        return unit(text - self.center) @ self.weights


@dataclass
class Growth:
    """Greedily extend the semantic basis. Test topics do not enter selection."""
    base: np.ndarray
    train: np.ndarray
    val: np.ndarray
    history: np.ndarray
    other: np.ndarray
    deviations: np.ndarray
    labels: np.ndarray
    prior: np.ndarray
    embeddings: dict
    rubrics: dict

    def loss(self, h):
        a, b = h[self.train], h[self.val]
        shift = self.deviations @ solve(a @ a.T, a @ b.T, 2.)
        return np.nanmean((self.labels - np.clip(self.prior + shift, 1., 5.))**2, axis=1)

    def proposals(self, h, used, include_rules=True, rng=None):
        s = self.train
        modes, _ = residual_modes(h[s], self.other, self.history)
        for name, text in self.embeddings.items():
            # A sham search scrambles the associations before learning a
            # projection, while preserving the embedding space and complexity.
            v = modes if rng is None else rng.permutation(modes)
            values = Direction.learn(text[s], v).apply(text)
            for i, col in enumerate(values.T):
                yield f"{name}_{i+1}", col.clip(-3., 3.)
        if include_rules:
            for name, col in self.rubrics.items():
                if name not in used:
                    z = col / np.sqrt(np.mean(col[s] ** 2)).clip(.01)
                    if rng is not None:
                        z = z.copy()
                        for part in (s, self.val):
                            z[part] = rng.permutation(z[part])
                    yield name, z.clip(-3., 3.)

    def fit(self, include_rules=True, steps=3, rng=None):
        """Proposal ranking and each confirmation use disjoint validation people."""
        h = self.base
        n = len(self.labels)
        search = np.arange(n//2)
        checks = np.array_split(np.arange(n//2, n), steps)
        trace, used = [], set()
        for check in checks:
            start = self.loss(h)
            best = None
            for label, axis in self.proposals(h, used, include_rules, rng):
                for weight in (.15, .4):
                    candidate = np.c_[h, weight * axis]
                    gain = start - self.loss(candidate)
                    if best is None or gain[search].mean() > best[0]:
                        best = (float(gain[search].mean()), label, weight, candidate, gain)
            if best is None:
                break
            rank, name, weight, candidate, gain = best
            confirm = float(gain[check].mean())
            ok = rank > 0 and confirm > 0
            trace.append(dict(proposal=name, weight=weight, rank_gain=rank,
                              check_gain=confirm, accepted=bool(ok)))
            if not ok:
                break
            used.add(name)
            h = candidate
        return h, trace
