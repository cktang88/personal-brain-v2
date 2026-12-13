"""Cross-cohort prediction of a first free choice after four forced observations."""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, softmax

HERE = Path(__file__).resolve().parent
URL = ("https://raw.githubusercontent.com/Zak-Hussain/LLM4BeSci/"
       "5c2bde51cf44c24880041b016b03ae77e29e9705/choice/choice.csv")
DIGEST = "e3f94034083aa6de7ac3ffae7874090fbbbb1416e0f679dd4476abdfa379a67c"
SEED = 17425
BUDGETS = (4, 16, 48)
SCENARIOS = ("short_to_long", "mixed_to_long", "long_to_long", "long_to_short")
DEV_REPS, TEST_REPS = 3, 24
CANDIDATES = {
    "linear": (1.,), "flexible": (1., 10., 100.),
    "side": (.1, .3, 1.), "calibration": (.1, .3, 1.), "shared": (.1, .3, 1.),
    "hierarchy": (.5, 1., 2.), "library": (.25, .5, 1.),
}
PERSONAL = ("side", "calibration", "shared", "hierarchy", "library")


@dataclass
class Panel:
    # Shapes are person x game, followed by the feature axis where applicable.
    linear: np.ndarray
    flexible: np.ndarray
    shared: np.ndarray
    separate: np.ndarray
    horizon: np.ndarray
    first: np.ndarray
    choice: np.ndarray

    def subset(self, people):
        return Panel(*(a[people] for a in vars(self).values()))


def fetch():
    path = HERE / ".cache" / "choice.csv"
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=45) as f:
            data = f.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected source data digest")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    return path


def design(frame):
    # Enforce source order before reshaping. Reward is read only for the four
    # forced trials. Later free choices play no role in outcomes or covariates.
    free = frame[frame.trial == 4]
    forced = frame[frame.trial < 4]
    n = 60 * 320
    if not (np.array_equal(free.participant, np.repeat(np.arange(60), 320))
            and np.array_equal(free.task, np.tile(np.arange(320), 60))
            and np.array_equal(frame.trial.to_numpy(), np.concatenate([np.arange(h) for h in free.horizon]))
            and np.array_equal(frame.horizon.to_numpy(), np.repeat(free.horizon.to_numpy(), free.horizon))
            and np.array_equal(frame.forced_choice, frame.trial < 4)):
        raise ValueError("Unexpected game order or forced-choice structure")
    for key in ("participant", "task"):
        if not np.array_equal(frame[key], np.repeat(free[key].to_numpy(), free.horizon)):
            raise ValueError("Game ID changed within trials")
    arms = forced.choice.to_numpy().reshape(n, 4)
    points = forced.reward.to_numpy().reshape(n, 4)
    long = (free.horizon.to_numpy() == 10)
    if not np.all(free.horizon.isin((5, 10))) or not np.all(np.isin(arms, (0, 1))):
        raise ValueError("Unexpected horizon or option")
    count = arms.sum(axis=1)
    if not np.all((count > 0) & (count < 4)) or not np.isfinite(points).all():
        raise ValueError("Invalid observations")
    mean1 = (points * arms).sum(1) / count
    mean0 = (points * (1-arms)).sum(1) / (4-count)
    gap = (mean1 - mean0) / 10
    info = 2 - count  # +1 if option 1 was sampled less, -1 if sampled more.
    stage = free.task.to_numpy()/160 - 1
    recent = 2*arms[:, -1] - 1
    one = np.ones(n)
    linear = np.column_stack((one, gap, info))
    shared = np.column_stack((linear, recent))
    curved = np.column_stack((shared, 2*arms[:, 0]-1, np.tanh(gap), np.sign(gap),
                               np.abs(info)*gap, np.abs(gap)*info, (mean1+mean0-100)*info/20,
                               stage, stage*gap, stage*info))

    def by_horizon(x):
        return np.column_stack((x * ~long[:, None], x * long[:, None]))

    # Prevent an exact replay from being counted as a new stimulus for a person.
    keys = np.column_stack((long, arms, points))
    first = ~pd.DataFrame(np.column_stack((free.participant, keys))).duplicated().to_numpy()
    source_keys = set(map(tuple, keys[31*320:]))
    if any(tuple(row) in source_keys for row in keys[:31*320]):
        raise ValueError("Cohort stimulus overlap")
    arrays = (by_horizon(linear), by_horizon(curved), shared, by_horizon(shared),
              long, first, free.choice.to_numpy())
    return Panel(*(a.reshape((60, 320) + a.shape[1:]) for a in arrays))


def load():
    fields = ["participant", "task", "trial", "forced_choice", "choice", "reward", "horizon"]
    return design(pd.read_csv(fetch(), usecols=fields))


def logistic(x, y, offset, precision, mask=1.):
    """Batched logistic MAP via damped Newton updates, with Laplace covariance."""
    p = x.shape[-1]
    coef = np.zeros(x.shape[:-2] + (p,))
    for _ in range(24):
        prob = expit(offset + (x @ coef[..., None])[..., 0])
        gradient = (x.swapaxes(-1, -2) @ ((y-prob)*mask)[..., None]
                    - precision @ coef[..., None])
        hessian = (x.swapaxes(-1, -2) @ (x * (prob*(1-prob)*mask)[..., None])
                   + precision)
        step = np.linalg.solve(hessian, gradient)[..., 0]
        coef += step / np.maximum(1., np.linalg.norm(step, axis=-1, keepdims=True))
        if np.abs(step).max() < 1e-7:
            break
    return coef, np.linalg.inv(hessian)


def population_fit(panel, kind, strength):
    x = getattr(panel, kind)[panel.first]
    return logistic(x, panel.choice[panel.first], 0., strength*np.eye(x.shape[1]))[0]


class Prior:
    def __init__(self, panel, pooled, strength):
        self.pooled = pooled
        self.beta = population_fit(panel, pooled, strength)
        offset = getattr(panel, pooled) @ self.beta
        # Empirical Bayes prior over side, payoff, information, and recency
        # slopes. Estimate both horizons jointly without forcing equal slopes.
        start = np.diag([.25, .5, .5, .25]*2)
        covariance = start
        for _ in range(12):
            coef, uncertainty = logistic(panel.separate, panel.choice, offset,
                                         np.linalg.inv(covariance), panel.first)
            second = coef.T @ coef / len(coef) + uncertainty.mean(axis=0)
            covariance = .85 * second + .15 * start
        self.cov = covariance
        self.experts = coef

    def logits(self, panel):
        return getattr(panel, self.pooled) @ self.beta


def history(panel, scenario, reps, seed):
    """Random nested subsets of eligible past games, independent of choices."""
    source, target = scenario.split("_to_")
    allowed = panel.first & (np.arange(320) < 160)
    if source != "mixed":
        allowed &= (panel.horizon == (source == "long"))
    future = panel.first & (np.arange(320) >= 160) & (panel.horizon == (target == "long"))
    if allowed.sum(axis=1).min() < max(BUDGETS) or not future.any(axis=1).all():
        raise ValueError("Insufficient history or future targets")
    u = np.random.default_rng(seed).random((reps, *allowed.shape))
    order = np.where(allowed, u, np.inf).argsort(axis=2)
    return order[:, :, :max(BUDGETS)], future


def metrics(prob, y, mask):
    """Return per-person losses and accuracy, averaging over histories first."""
    p = np.clip(prob, 1e-6, 1-1e-6)
    nll = -y*np.log(p) - (1-y)*np.log1p(-p)
    accuracy = .5 + .5*np.sign(p-.5)*(2*y-1)
    def per_person(values):
        return ((values*mask).sum(axis=-1)/mask.sum(axis=-1)).mean(axis=0)
    return np.stack([per_person(v) for v in (nll, (p-y)**2, accuracy)], axis=-1)


def personalize(prior, panel, offset, ix, name, scale):
    """Infer parameters from the support only, then apply to any target history."""
    people = np.arange(len(panel.choice))
    rows = (people[:, None], ix)
    draws = np.arange(len(ix))[:, None]
    y, base = panel.choice[rows], offset[rows]
    if name == "library":
        logits = base[..., None] + panel.separate[rows] @ prior.experts.T
        loglik = (y[..., None]*logits - np.logaddexp(0., logits)).sum(axis=-2)
        weights = softmax(scale*loglik, axis=-1)
        pred = expit(offset[..., None] + panel.separate @ prior.experts.T)
        return lambda ids: np.einsum("rpk,ptk->rpt", weights[draws, ids], pred)
    if name == "hierarchy":
        x = panel.separate
        precision = np.linalg.inv(scale * prior.cov)
    elif name == "calibration":
        x = np.stack((np.ones_like(offset), offset), axis=-1)
        precision = np.eye(2)/scale
    elif name == "side":
        x = panel.shared[..., :1]
        precision = np.eye(1)/scale
    else:
        x = panel.shared
        precision = np.eye(4)/scale
    if name == "scratch":
        base, offset = np.zeros_like(base), np.zeros_like(offset)
    coef, cov = logistic(x[rows], y, base, precision)
    # MacKay's approximation integrates over coefficient uncertainty.
    def predict(ids):
        params = coef[draws, ids].copy()
        if name == "calibration":
            # A nonnegative temperature may soften but cannot invert evidence.
            params[..., 1] = np.maximum(-1., params[..., 1])
        mean = offset + (x @ params[..., None])[..., 0]
        variance = ((x @ cov[draws, ids])*x).sum(axis=-1)
        return expit(mean / np.sqrt(1 + np.pi*variance/8))
    return predict


def run_fold(reference, evaluation, pooled, selected, fold, validation):
    prior = Prior(reference, pooled, selected[pooled])
    off = prior.logits(evaluation)
    ids = np.arange(len(evaluation.choice))
    reps = DEV_REPS if validation else TEST_REPS
    fixed = {"maximize": .5 + .5*np.sign(evaluation.shared[:, :, 1])}
    for kind in ("linear", "flexible"):
        beta = population_fit(reference, kind, selected[kind])
        fixed[kind] = expit(getattr(evaluation, kind) @ beta)
    result = {}
    for j, scenario in enumerate(SCENARIOS):
        order, mask = history(evaluation, scenario, reps, [SEED, fold, j])
        # The same derangement is applied to each person's complete policy, never
        # to raw choices across different games. Vary it over support draws.
        swap = np.array([np.roll(ids, 1 + r % (len(ids)-1)) for r in range(reps)])
        for b in BUDGETS:
            scores = {}
            measure = lambda p: metrics(p, evaluation.choice, mask)
            for name, prob in fixed.items():
                scores[name] = measure(prob[None])
            for name in (*PERSONAL, "scratch"):
                grid = (1.,) if name == "scratch" else (CANDIDATES[name] if validation else (selected[name],))
                for scale in grid:
                    predict = personalize(prior, evaluation, off, order[:, :, :b], name, scale)
                    key = f"{name}_{scale}" if validation else name
                    scores[key] = measure(predict(ids))
                    if not validation and name in PERSONAL:
                        # Apply one different person's policy per draw.
                        scores[name+"_swap"] = measure(predict(swap))
            result[scenario, b] = scores
    return result


def validate(source):
    # Five held-person folds within the reference cohort. Every scoring window
    # follows its support in game order, using only first presentations.
    rows = np.random.default_rng(SEED).permutation(len(source.choice))
    folds = [(source.subset(np.setdiff1d(rows, test)), source.subset(test))
             for test in np.array_split(rows, 5)]
    selected, loss = {}, {}
    for kind in ("linear", "flexible"):
        for strength in CANDIDATES[kind]:
            scores = []
            for a, b in folds:
                p = expit(getattr(b, kind) @ population_fit(a, kind, strength))
                for is_long in [True, False]:
                    mask = b.first & (np.arange(320) >= 160) & (b.horizon == is_long)
                    scores.extend(metrics(p[None], b.choice, mask)[:, 0])
            loss[f"{kind}_{strength}"] = float(np.mean(scores))
        selected[kind] = min(CANDIDATES[kind], key=lambda z: loss[f"{kind}_{z}"])
    pooled = min(("linear", "flexible"), key=lambda k: loss[f"{k}_{selected[k]}"])
    accumulated = {}
    for i, (a, b) in enumerate(folds):
        run = run_fold(a, b, pooled, selected, i, validation=True)
        for scores in run.values():
            for key, s in scores.items():
                accumulated.setdefault(key, []).extend(s[:, 0])
    grid = {key: float(np.mean(v)) for key, v in accumulated.items()}
    for kind in PERSONAL:
        selected[kind] = min(CANDIDATES[kind], key=lambda z: grid[f"{kind}_{z}"])
    candidate = min(PERSONAL, key=lambda k: grid[f"{k}_{selected[k]}"])
    return dict(pooled=pooled, candidate=candidate, selected=selected,
                pooled_validation_nll=loss, protocol_validation_nll=grid)


def test(reference, evaluation, tuning):
    candidate = tuning["candidate"]
    result = run_fold(reference, evaluation, tuning["pooled"], tuning["selected"], 9, False)
    n = len(evaluation.choice)
    weights = np.random.default_rng(SEED+1).multinomial(n, np.full(n, 1/n), size=5000)/n
    def compare(a, b):
        delta = (b - a) * np.array([1, 1, -1])
        interval = np.quantile(weights @ delta, [.025, .975], axis=0)
        return dict(mean=delta.mean(axis=0).tolist(), interval=interval.T.tolist(),
                    improved_nll=int((delta[:, 0] > 0).sum()))
    out = {}
    for (scenario, b), scores in result.items():
        _, mask = history(evaluation, scenario, 1, SEED)
        metrics_out = {k: v.mean(axis=0).tolist() for k, v in scores.items()}
        diff = {k: compare(scores[candidate], v) for k, v in scores.items() if k != candidate}
        for size in BUDGETS:
            if size != b:
                diff[f"budget_{size}"] = compare(scores[candidate], result[scenario, size][candidate])
        if scenario == "short_to_long":
            for alternative in ("mixed_to_long", "long_to_long"):
                diff[alternative] = compare(scores[candidate], result[alternative, b][candidate])
        out.setdefault(scenario, {})[str(b)] = dict(targets=int(mask.sum()),
                                                   scores=metrics_out, gains=diff)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["validate", "test"])
    stage = parser.parse_args().stage
    panel = load()
    reference = panel.subset(slice(31, 60))
    cfg = dict(digest=DIGEST, seed=SEED, budgets=list(BUDGETS), reps=[DEV_REPS, TEST_REPS],
               source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path = HERE / "validation.json"
    if stage == "validate":
        output = dict(config=cfg, **validate(reference))
        path.write_text(json.dumps(output, indent=2)+"\n")
        print(json.dumps(output, indent=2))
    else:
        tuning = json.loads(path.read_text())
        if tuning["config"] != cfg:
            parser.error("Re-run validation after changing the experiment")
        output = test(reference, panel.subset(slice(0, 31)), tuning)
        results = dict(config=cfg, metrics=["log_loss", "brier", "accuracy"],
                       candidate=tuning["candidate"], pooled=tuning["pooled"], results=output)
        (HERE / "results.json").write_text(json.dumps(results, indent=2)+"\n")
        for scenario, runs in output.items():
            for b, record in runs.items():
                print(scenario, b, record["targets"])
                for key, value in record["scores"].items():
                    print(key, np.round(value, 5))


if __name__ == "__main__":
    main()
