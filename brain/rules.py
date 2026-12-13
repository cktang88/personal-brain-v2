"""Falsifiable decision programs, exact observational aliases and active experiments."""
import numpy as np
from scipy.special import softmax


class Rules:
    """Pool programs indistinguishable in the training world BEFORE inferring prevalence.

    One row per candidate program. Columns are binary decisions. Predictions for
    new worlds come from executing the same programs on changed consequences.
    Rows may contain identical training predictions and disagree in a new world.
    Fitting the historical response likelihood cannot distinguish such aliases.
    """
    def __init__(self, observed_world, future_world, names, errors=(.015, .12, .42)):
        a, b = np.asarray(observed_world), np.asarray(future_world)
        if a.ndim != 2 or b.ndim != 2 or not len(a) or len(a) != len(b) or len(names) != len(a):
            raise ValueError("Each program needs historical and future predictions")
        if not np.isin(a, [0, 1]).all() or not np.isin(b, [0, 1]).all():
            raise ValueError("Program execution must return binary decisions")
        # Collapse exact behavioral duplicates in BOTH worlds. A densely sampled
        # parameter grid must not give its signatures a larger prior probability.
        _, unique = np.unique(np.c_[a,b], axis=0, return_index=True)
        self.names = np.array(names)[unique]
        self.future = b[unique].astype(float)
        self.history, self.group = np.unique(a[unique], axis=0, return_inverse=True)
        self.group = self.group.ravel()
        self.errors = np.asarray(errors)
        self.p = self.history.shape[1]
        if not ((self.errors > 0) & (self.errors < .5)).all():
            raise ValueError("Lapse rates must lie in (0, .5)")
        self.prob = self._lapse(self.history)
        lower = np.ones((len(self.history), b.shape[1]))
        upper, total = np.zeros_like(lower), np.zeros_like(lower)
        np.minimum.at(lower, self.group, self.future)
        np.maximum.at(upper, self.group, self.future)
        np.add.at(total, self.group, self.future)
        self.target = self._lapse(total / np.bincount(self.group)[:, None])
        self.low, self.high = self._lapse(lower), self._lapse(upper)
        self.prior = np.full(len(self.prob), 1. / len(self.prob))

    def _lapse(self, prototypes):
        e = self.errors[:, None, None]
        return (e + (1 - 2*e) * prototypes).reshape(-1, prototypes.shape[1])

    def fit(self, answers, steps=50, mass=5.):
        """EM on reference participants only. No target likelihood enters."""
        x = np.asarray(answers)
        if x.shape[1] != self.p or not np.isin(x, [0, 1]).all():
            raise ValueError("Invalid observation matrix")
        x, count = np.unique(x, axis=0, return_counts=True)
        ll = x @ np.log(self.prob).T + (1-x) @ np.log1p(-self.prob).T
        for _ in range(steps):
            expected = count @ softmax(ll + np.log(self.prior), axis=1)
            self.prior = (expected + mass/len(expected)) / (count.sum()+mass)
        return self

    def posterior(self, answers):
        w = self.prior.copy()
        for j, value in answers.items():
            if not 0 <= j < self.p or value not in (0, 1):
                raise ValueError("Invalid evidence")
            w *= self.prob[:, j] if value else 1. - self.prob[:, j]
            w /= w.sum()
        return w

    def witness(self, answers, target):
        """Show two programs with identical *entire* historical signatures."""
        w = self.posterior(answers).reshape(len(self.errors), -1).sum(0)
        for g in np.argsort(-w):
            options = np.flatnonzero(self.group == g)
            bits = self.future[options, target]
            if bits.max() != bits.min():
                return dict(mass=float(w[g]), target=int(target),
                            history=self.history[g].astype(int).tolist(),
                            predicts_zero=str(self.names[options[bits.argmin()]]),
                            predicts_one=str(self.names[options[bits.argmax()]]))
        return None

    def challenge(self, answers, available, objective, robust=True):
        """Which probe reduces ambiguity about a change of judgment?

        Each row of objective expresses a contrast between future choices.
        For ordinary squared loss the one-step reduction is covariance²/variance.
        For the robust score, each equivalence class may put all its posterior
        mass on ANY compatible extrapolation. Subtract the worst shift before
        giving the probe credit. This is a lower bound coordinate by coordinate.
        """
        w = self.posterior(answers)
        idx = [j for j in available if j not in answers]
        if not idx:
            return None
        q = self.prob[:, idx]
        mean = w @ q
        centered = (q - mean).T * w
        if robust:
            # Exact endpoints for each contrast, respecting dependence between
            # the two future answers inside one program.
            effects = self.future @ np.asarray(objective).T
            shape = (len(self.history), effects.shape[1])
            lo, hi = np.full(shape, np.inf), np.full(shape, -np.inf)
            np.minimum.at(lo, self.group, effects)
            np.maximum.at(hi, self.group, effects)
            lo, hi = self._lapse(lo), self._lapse(hi)
            # _lapse adds an offset which cancels for contrasts only after
            # subtracting it within each lapse component.
            correction = np.repeat(self.errors, len(self.history))[:, None] * (
                1 - np.asarray(objective).sum(1))
            lo, hi = lo - correction, hi - correction
            cov = np.maximum(0., np.abs(centered @ ((lo+hi)/2)) -
                             np.abs(centered) @ ((hi-lo)/2))
        else:
            cov = centered @ (self.target @ np.asarray(objective).T)
        gain = (cov**2).mean(1) / (mean * (1-mean))
        return int(idx[gain.argmax()])

    def replay(self, x, available, objective, budget=3, robust=True):
        """Query a hidden response matrix without reading unselected cells."""
        available = list(available)
        if not 0 <= budget <= len(set(available)) or any(not 0 <= j < self.p for j in available):
            raise ValueError("Budget exceeds available distinct probes or invalid index")
        ids = np.empty((len(x), budget), int)
        weights = np.empty((len(x), len(self.prob)))
        def visit(rows, path):
            if not len(rows):
                return
            if len(path) == budget:
                weights[rows] = self.posterior(path)
                return
            j = self.challenge(path, available, objective, robust)
            ids[rows, len(path)] = j
            values = x[rows, j]
            if not np.isin(values, [0, 1]).all():
                raise ValueError("Missing answer")
            for bit in [0, 1]:
                visit(rows[values == bit], {**path, j: bit})
        visit(np.arange(len(x)), {})
        return weights @ self.target, ids, weights

    def resolve(self, answers, available, objective, strategy="alias"):
        """Plan one test outside the original world, including a test of aliases.

        objective maps future predictions to the things we care about. The
        candidate columns must be distinct from those being forecast. Return
        the probe index, and the conditional future forecasts for both answers.
        """
        idx = np.asarray(available, int)
        op = np.asarray(objective, float)
        if not len(idx) or np.any(op[:, idx]):
            raise ValueError("The diagnostic cannot be an outcome being scored")
        # Expand equivalence classes only at an intervention that can split them.
        w = self.posterior(answers).reshape(len(self.errors), -1)
        wt = (w[:, self.group] / np.bincount(self.group)[self.group]).ravel()
        p = self._lapse(self.future)
        q = p[:, idx]
        marginal = wt @ q
        outcome = p @ op.T
        if strategy == "alias":
            # Conditional on the old-world signature and lapse level, what
            # covariance remains? Remove all between-signature information.
            # Average the squared covariance across possible objectives and
            # signatures. Old-world evidence can never reduce this component.
            mu = self.target.reshape(len(w), -1, p.shape[1])[:, self.group].reshape(p.shape)
            shift = (p-mu) @ op.T
            signal = q[:, :, None] * shift[:, None, :]
            signal = signal.reshape(len(w), len(self.group), -1)
            groups = np.zeros((*w.shape, signal.shape[2]))
            for a in range(len(w)):
                np.add.at(groups[a], self.group, signal[a])
            groups /= np.bincount(self.group)[None, :, None]
            cov = groups.reshape(w.size, len(idx), len(op))
            rate = self.target[:, idx]
            gain = w.ravel() @ ((cov*cov).mean(2) / (rate*(1.-rate)))
        elif strategy == "ordinary":
            cov = ((q - marginal).T * wt) @ outcome
            gain = (cov**2).mean(1) / (marginal*(1-marginal))
        elif strategy == "uncertainty":
            gain = marginal*(1-marginal)
        else:
            raise ValueError(strategy)
        j = int(idx[gain.argmax()])
        update = wt * np.stack([1-p[:, j], p[:, j]])
        return j, (update / update.sum(1, keepdims=True)) @ p
