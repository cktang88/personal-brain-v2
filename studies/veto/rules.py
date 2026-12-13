"""Controlled-English vetoes and a matched family allowing compensatory tradeoffs."""
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax


# A rule's action is to switch from the person's higher rating to their lower one.
# An exception overrides a veto. Observed scores can deviate from either rating.
SINGLES = ["there is action", "there is contact", "harm is intended", "there is omission"]
PAIRS = [
    "there is action or harm is intended",
    "there is contact or harm is intended",
    "there is omission or harm is intended",
    "there is omission or there is contact",
    "there is action unless harm is foreseen only",
    "there is contact unless harm is foreseen only",
    "there is omission unless harm is foreseen only",
    "harm is intended unless there is contact",
    "there is action unless there is contact",
    "there is contact unless harm is intended",
    "there is action unless harm is intended",
    "there is omission unless harm is intended",
]
PROGRAMS = ["Veto if " + condition for condition in SINGLES + PAIRS]


def execute(text, action, contact, intent, compensate=False):
    """Evaluate a rule on scalars or arrays. Only the grammar below is accepted."""
    action, contact, intent = np.broadcast_arrays(action, contact, intent)
    if not np.isin([action, contact, intent], [0, 1]).all() or (contact > action).any():
        raise ValueError("Expected binary codes with contact implying action")
    values = {
        "there is action": action.astype(float),
        "there is contact": contact.astype(float),
        "there is omission": 1. - action,
        "harm is intended": intent.astype(float),
        "harm is foreseen only": 1. - intent,
    }
    if not text.startswith("Veto if "):
        raise ValueError("Expected a veto clause")
    condition = text.removeprefix("Veto if ")
    if condition in values:
        return values[condition]
    for op in (" or ", " unless "):
        if op in condition:
            left, right = condition.split(op, 1)
            if left not in values or right not in values:
                raise ValueError("Unrecognized predicate")
            a, b = values[left], values[right]
            if op == " unless ":
                b = 1. - b
            if compensate:
                return (a+b)/2
            return np.maximum(a, b) if op == " or " else np.minimum(a, b)
    raise ValueError("Unrecognized clause")


def profiles(kind):
    """Remove duplicate functions before putting prior mass on them."""
    if kind not in ("veto", "tradeoff", "both", "style"):
        raise ValueError(kind)
    cell = np.arange(6)
    found = {}
    for soft in (False, True):
        if kind != "both" and kind != ("tradeoff" if soft else "veto"):
            continue
        for text in PROGRAMS:
            cost = execute(text, cell >= 2, cell >= 4, cell % 2, soft)
            # Match the range of all penalties, regardless of design constraints.
            penalty = (cost-cost.min())/np.ptp(cost)
            found.setdefault(tuple(penalty), (text, soft))
    return np.asarray(list(found), float).reshape(-1, 6), list(found.values())


def components(kind):
    """Categorical emissions indexed by personal program, treatment, rating."""
    cost, _ = profiles(kind)
    values = np.arange(1., 8.)
    assignments = [np.repeat(values[:, None], 6, axis=1)]
    for lower, higher in zip(*np.triu_indices(len(values), 1)):
        assignments.append(values[higher] - cost*(higher-lower))
    ideal = np.vstack(assignments)
    distance = np.abs(ideal[:, :, None] - values)
    # Heavy tails allow individual responses to contradict a person's latent rule.
    return np.concatenate([.92*softmax(-distance/s, axis=2) + .08/7
                           for s in (.4, 1.3, 2.5)])


def counts(cells, ratings):
    a = np.asarray(ratings)
    if a.ndim != 2 or len(cells) != a.shape[1] or not np.isin(a, np.arange(1,8)).all():
        raise ValueError("Expected one row of ratings per person on the 1–7 scale")
    codes = (np.asarray(cells)*7 + a - 1).astype(int)
    result = np.zeros((len(a), 42))
    np.add.at(result, (np.arange(len(a))[:, None], codes), 1.)
    return result


@dataclass
class Population:
    log_probs: np.ndarray
    expectation: np.ndarray
    prior: np.ndarray

    @classmethod
    def fit(cls, kind, cells, ratings):
        probs = components(kind)
        log_probs = np.log(probs).reshape(len(probs), -1).T.copy()
        log_joint = counts(cells, ratings) @ log_probs
        # EM for a common mixing distribution. A symmetric Dirichlet prior
        # adds a total of five effective people across all components.
        prior = np.full(len(probs), 1./len(probs))
        for _ in range(100):
            posterior = softmax(log_joint + np.log(prior), axis=1)
            new = (posterior.sum(0) + 5./len(probs))/(len(ratings)+5.)
            if np.abs(new-prior).sum() < 1e-6:
                prior = new
                break
            prior = new
        return cls(log_probs, probs @ np.arange(1., 8.), prior)

    def infer(self, cells, ratings):
        posterior = softmax(counts(cells, ratings) @ self.log_probs + np.log(self.prior), axis=1)
        return posterior @ self.expectation
