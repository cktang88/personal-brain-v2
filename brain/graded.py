"""Logistic graded-response calibration and adaptive measurement for 1–5 items."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax


GRID = np.linspace(-5, 5, 61)
PRIOR = softmax(-.5*GRID**2)
CATEGORIES = np.arange(1, 6)


def curves(parameters):
    """The four exceedance probabilities are logistic with ordered thresholds."""
    w = parameters.reshape(-1, 5)
    slope = np.exp(w[:, :1])
    cuts = w[:, 1:2] + np.cumsum(np.c_[np.zeros(len(w)), np.exp(w[:, 2:])], axis=1)
    s = expit(slope[:, None, :] * GRID[None, :, None] - cuts[:, None, :])
    p = np.concatenate((1-s[:, :, :1], -np.diff(s, axis=2), s[:, :, -1:]), axis=2)
    return p.clip(1e-30), s, slope, cuts


def objective(parameters, indicators):
    """Negative marginal log likelihood and gradient, summed over respondents."""
    p, s, slope, _ = curves(parameters)
    # Flatten item and category axes together for likelihood and counts.
    logs = np.log(p).transpose(0, 2, 1).reshape(-1, len(GRID))
    joint = indicators @ logs + np.log(PRIOR)
    marginal = logsumexp(joint, axis=1)
    posterior = np.exp(joint - marginal[:, None])
    counts = (indicators.T @ posterior).reshape(len(p), 5, -1).transpose(0, 2, 1)
    # A threshold moves probability from one adjacent category to the other.
    derivatives = np.diff(counts/p, axis=2)*s*(1-s)
    slope_grad = (derivatives.sum(2)*GRID).sum(1)*slope[:, 0]
    cuts_grad = -derivatives.sum(1)
    cumulative = np.cumsum(cuts_grad[:, ::-1], axis=1)[:, ::-1]
    cumulative[:, 1:] *= np.exp(parameters.reshape(-1, 5)[:, 2:])
    return -marginal.sum(), -np.c_[slope_grad, cumulative].ravel()


def calibrate(ratings):
    """One positive-slope dimension with independently estimated item thresholds."""
    if ratings.ndim != 2 or not np.isin(ratings, CATEGORIES).all():
        raise ValueError("A complete 1–5 calibration matrix is required")
    indicators = (ratings[:, :, None] == CATEGORIES).astype(float)
    histogram = indicators.sum(0) + .5
    frac = np.cumsum(histogram[:, :-1], axis=1)/histogram.sum(1, keepdims=True)
    cuts = 1.3*np.log(frac/(1-frac))
    initial = np.c_[np.full(len(cuts), .3), cuts[:, 0], np.log(np.diff(cuts))].ravel()
    result = minimize(objective, initial, args=(indicators.reshape(len(ratings), -1),),
                      jac=True, method="L-BFGS-B",
                      bounds=[(-3., 1.8), (-12., 10.), *[(-5., 2.5)]*3]*len(cuts),
                      options={"ftol":1e-11, "maxiter":400})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.reshape(-1, 5)


def gain(posterior, likelihood, functions):
    """Expected decrease in summed posterior variances for functions of one trait.

    posterior[person, node], likelihood[item, node, rating], functions[node, output].
    The law of total variance turns a re-fit per answer into a matrix product.
    """
    prob = likelihood.transpose(1,0,2).reshape(len(GRID),-1)
    predictive = (posterior @ prob).clip(1e-30)
    mean = posterior @ functions
    amount = np.zeros_like(predictive)
    for k, column in enumerate(functions.T):
        joint = (posterior*column) @ prob
        amount += (joint - predictive*mean[:, k:k+1])**2
    return (amount/predictive).reshape(len(posterior),len(likelihood),5).sum(2)


@dataclass
class Bank:
    dimension: np.ndarray
    orientation: np.ndarray
    params: np.ndarray

    def __post_init__(self):
        p, s, slope, _ = curves(self.params)
        mid = len(GRID)//2
        ds = slope*s[:, mid]*(1-s[:, mid])
        dp = np.c_[-ds[:,0], -np.diff(ds,axis=1), ds[:,-1]]
        self.info = (dp**2 / p[:,mid]).sum(1)
        # All external inputs and outputs stay on the original rating scale.
        p[self.orientation<0] = p[self.orientation<0, :, ::-1].copy()
        self.prob = p
        self.mean = p @ CATEGORIES
        self.dimensions = np.unique(self.dimension)
        if not np.array_equal(self.dimensions,np.arange(len(self.dimensions))):
            raise ValueError("Use contiguous zero-based dimension indices")

    @classmethod
    def fit(cls, answers, dimension, orientation):
        if (answers.shape[1] != len(dimension) or len(orientation) != len(dimension)
                or not np.isin(orientation, [-1,1]).all()):
            raise ValueError("Check item count and orientation")
        params = np.empty((len(dimension),5))
        for k in np.unique(dimension):
            mask = dimension==k
            params[mask] = calibrate(3+(answers[:,mask]-3)*orientation[mask])
        return cls(dimension, orientation, params)

    def start(self, count):
        return np.broadcast_to(PRIOR, (count,len(self.dimensions),len(GRID))).copy()

    def update(self, posterior, item, rating):
        """Observe one item per person. Mutates the corresponding posterior only."""
        if not np.isin(rating, CATEGORIES).all():
            raise ValueError("Expected a 1–5 rating")
        row = np.arange(len(posterior))
        k = self.dimension[item]
        u = posterior[row,k]*self.prob[item,:,np.asarray(rating,int)-1]
        posterior[row,k] = u/u.sum(1,keepdims=True)

    def predict(self, posterior, indices):
        return np.einsum("nig,ig->ni", posterior[:,self.dimension[indices]], self.mean[indices])

    def fixed(self, eligible, budget):
        """Greedy reduction of inverse test information at theta=0, unit prior."""
        precision = np.ones(len(self.dimensions))
        history = []
        for _ in range(budget):
            v = precision[self.dimension]
            scores = 1/v-1/(v+self.info)
            scores[~eligible] = -np.inf
            scores[history] = -np.inf
            j = int(scores.argmax())
            history.append(j)
            precision[self.dimension[j]] += self.info[j]
        return np.array(history)

    def project(self, weights):
        """Project unobserved item response functions through a linear readout."""
        out = []
        for k in self.dimensions:
            idx = self.dimension==k
            f = self.mean[idx].T @ weights[idx]
            # Compact spatial coordinates by rotation. The trace is invariant.
            u,s,_ = np.linalg.svd(f-f.mean(0),full_matrices=False)
            out.append(u[:,s>1e-10]*s[s>1e-10])
        return out

    def next(self, posterior, available, functions=None):
        scores = np.full(available.shape, -np.inf)
        for k in self.dimensions:
            col = (self.dimension==k) & available.any(0)
            if col.any():
                f = GRID[:,None] if functions is None else functions[k]
                scores[:,col] = gain(posterior[:,k],self.prob[col],f)
        scores[~available] = -np.inf
        return scores.argmax(1)
