"""Plan a short interview to distinguish competing *changes* in judgment.

Rows are people. Each column of X is a possible binary observation. A row of
effects is a hypothesis about which interventions will change a person's mind.
The library comes from real paired judgments in an analogous setting. Neither
the choices to forecast nor the respondent being learned occur in this library.
"""
from itertools import combinations

import numpy as np


class Contrast:
    """Finite posterior with exact, non-myopic design over short binary interviews.

    Learn on one setting, ask probes individually, apply the resulting mixture of
    change patterns in an unseen setting with the same intervention coordinates.
    """
    def __init__(self, x, effects, depth=3, shrink=8.):
        self.x = np.asarray(x)
        self.effects = np.asarray(effects, float)
        if self.x.ndim != 2 or self.effects.ndim != 2 or len(x) != len(effects):
            raise ValueError("Need aligned people by probe and people by effect matrices")
        if not np.isin(x, [0, 1]).all() or not np.isfinite(effects).all():
            raise ValueError("Need complete binary probes and finite effects")
        self.n, self.width = self.x.shape
        if not 1 <= depth <= min(self.width, 4) or self.n < 2 or shrink <= 0:
            raise ValueError("Invalid design size or shrinkage")
        self.depth, self.shrink = depth, shrink
        self.x = self.x.astype(int)
        self.mean = self.effects.mean(0)
        self.cost, self.action, self.greedy = {}, {}, {}
        self._compile()

    def _compile(self):
        # Signed effects are centered for the leave-one-person-out calculation.
        y = self.effects - self.mean
        data = np.c_[np.ones(self.n), (y*y).sum(1), y]
        for k in range(self.depth, -1, -1):
            for cols in combinations(range(self.width), k):
                code = self.x[:, cols] @ (1 << np.arange(k))
                agg = np.zeros((2**k, data.shape[1]))
                np.add.at(agg, code, data)
                n, energy, total = agg[:, 0], agg[:, 1], agg[:, 2:]
                # For a person i in a leaf, LOO prediction is
                # (sum_in_leaf - y_i - shrink*y_i/(N-1)) / (n-1+shrink).
                # This also removes i from the overall mean used for shrinkage.
                norm = (total**2).sum(1)
                den = n - 1 + self.shrink
                b = den + 1 + self.shrink/(self.n-1)
                self.cost[cols] = (b*b*energy + (n-2*b)*norm) / np.where(n > 0, den, 1.)**2
        self.fixed = min((s for s in self.cost if len(s) == self.depth),
                         key=lambda s: self.cost[s].sum())
        future = {}
        for cols, losses in self.cost.items():  # deeper subsets come first
            k = len(cols)
            if k == self.depth:
                future[cols] = losses
                continue
            options = np.array([j for j in range(self.width) if j not in cols])
            after, immediate = [], []
            for j in options:
                s = tuple(sorted((*cols, j)))
                bit = s.index(j)
                # Insert the next answer bit in the canonical sorted code.
                h = np.arange(2**k)
                zero = h + ((h >> bit) << bit)
                one = zero + (1 << bit)
                after.append(future[s][zero] + future[s][one])
                immediate.append(self.cost[s][zero] + self.cost[s][one])
            future[cols] = np.min(after, axis=0)
            self.action[cols] = options[np.argmin(after, axis=0)]
            self.greedy[cols] = options[np.argmin(immediate, axis=0)]
        self.fixed_objective = float(self.cost[self.fixed].sum() / self.effects.size)
        self.planning_loss = float(future[()][0] / self.effects.size)

    def _path(self, answers):
        cols = tuple(sorted(answers))
        if any(not 0 <= j < self.width or answers[j] not in (0, 1) for j in cols):
            raise ValueError("Expected probe index and binary response")
        return cols, sum(int(answers[j]) << i for i, j in enumerate(cols))

    def next_probe(self, answers, policy="lookahead"):
        """Only responses already given may affect this decision."""
        cols, code = self._path(answers)
        if len(cols) >= self.depth:
            return None
        if policy == "fixed":
            return next(j for j in self.fixed if j not in answers)
        return int({"lookahead": self.action, "greedy": self.greedy}[policy][cols][code])

    def posterior(self, answers):
        """Distribution over empirical change hypotheses, retaining a fallback."""
        cols, _ = self._path(answers)
        matching = np.ones(self.n, bool)
        for j in cols:
            matching &= self.x[:, j] == answers[j]
        weights = matching + self.shrink / self.n
        return weights / weights.sum()

    def predict(self, answers):
        return self.posterior(answers) @ self.effects

    def replay(self, x, policy="lookahead"):
        """Return predictions, revealed probe IDs and full hypothesis weights."""
        x = np.asarray(x)
        order = np.empty((len(x), self.depth), int)
        w = np.zeros((len(x), self.n))
        def visit(rows, path):
            if not len(rows):
                return
            j = self.next_probe(path, policy)
            if j is None:
                w[rows] = self.posterior(path)
                return
            order[rows, len(path)] = j
            answer = x[rows, j]
            if not np.isin(answer, [0, 1]).all():
                raise ValueError("Missing or invalid response to requested probe")
            for z in (0, 1):
                visit(rows[answer == z], {**path, j: z})
        visit(np.arange(len(x)), {})
        return w @ self.effects, order, w
