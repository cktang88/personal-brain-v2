"""Crossed new-person and new-story transfer on the Cushman trolley experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
URL = ("https://raw.githubusercontent.com/rmcelreath/rethinking/"
       "e3c265b5f63744375e1ff77df1cf56deb314c0bb/data/Trolley.csv")
SHA256 = "4255f05e188831a03cd43a7de78ebf65f3ff9c14cf3302a8abd69530e826a13a"
SEED = 200617
BUDGETS = (2, 4, 8, 16)
DEV_DRAWS, TEST_DRAWS = 8, 64
LAMBDAS = (0.5, 1., 2., 4., 8., 16.)
LEARNED = ("style", "direct", "naive", "disjoint", "mixture_style", "mixture")
NBOOT = 5000


@dataclass
class Panel:
    y: np.ndarray
    story: np.ndarray
    cell: np.ndarray
    features: np.ndarray


def load() -> Panel:
    path = ROOT / ".cache" / "Trolley.csv"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=45) as f:
            data = f.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Trolley.csv digest mismatch")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    rows = list(csv.DictReader(io.StringIO(data.decode()), delimiter=";"))
    people = {p: i for i, p in enumerate(sorted({r["id"] for r in rows}))}
    cases = {q: j for j, q in enumerate(sorted({r["case"] for r in rows}))}
    if (len(people), len(cases), len(rows)) != (331, 30, 9930):
        raise ValueError("Unexpected panel dimensions")
    y = np.full((len(people), len(cases)), np.nan)
    attrs = {}
    for r in rows:
        j = cases[r["case"]]
        values = (r["story"], int(r["action2"]), int(r["contact"]), int(r["intention"]))
        if attrs.setdefault(j, values) != values:
            raise ValueError("Treatment code changed within a vignette")
        y[people[r["id"]], j] = float(r["response"])
    if not np.all((y >= 1) & (y <= 7)):
        raise ValueError("Missing or out of range rating")
    story, action, contact, intent = zip(*(attrs[i] for i in range(len(cases))))
    a, c, t = np.array([action, contact, intent])
    if (c > a).any():
        raise ValueError("Contact requires action")
    # Omission / action / contact crossed with foreseen / intentional harm.
    cell = 2 * (a + c) + t
    a, c, t = 2*a - 1, 2*c - 1, 2*t - 1
    # Fixed personal prior. Marginal scales are in points on the 1–7 scale.
    features = np.column_stack((np.full(len(a), 1.4), .6*a, .6*c, .6*t, .3*a*t, .3*c*t))
    return Panel(y, np.array(story), cell, features)


def split(n):
    return np.split(np.random.default_rng(SEED).permutation(n), [170, 235])


def psd(a):
    eig, vec = np.linalg.eigh((a + a.T) / 2)
    return (vec * np.maximum(0., eig)) @ vec.T


def contrast(m):
    i, j = np.triu_indices(m, 1)
    return np.eye(m)[i] - np.eye(m)[j]


def moments(cov, source_cell, same_story):
    # Average covariance over item pairs with like treatments and *different* stories.
    onehot = np.eye(6)[source_cell]
    different = (~same_story).astype(float)
    counts = onehot.T @ different @ onehot
    if counts.min() == 0:
        raise ValueError("Need two stories per treatment")
    v = psd((onehot.T @ (cov * different) @ onehot) / counts)
    remainder = cov - onehot @ v @ onehot.T
    off_diag = same_story & ~np.eye(len(cov), dtype=bool)
    story_var = max(0., remainder[off_diag].mean())
    noise_var = max(.05, np.trace(remainder)/len(cov) - story_var)
    return v, story_var, noise_var


class Fold:
    """Only source labels enter the fit. Targets supply treatment attributes only."""

    def __init__(self, y_train, cells, stories, target_cells, group=False):
        if y_train.shape[1] != len(cells):
            raise ValueError("Mismatch between source ratings and design")
        self.cells = cells
        self.targets = target_cells
        self.mean = y_train.mean(axis=0)
        k = np.cov(y_train, rowvar=False)
        z = np.eye(6)[cells]
        pool = z.T / z.sum(axis=0)[:, None]
        self.mu = pool @ self.mean
        self.base = self.mu[target_cells]
        same_story = stories[:, None] == stories
        v, story, noise = moments(k, cells, same_story)
        self.noise = noise
        self.v_all = z @ v
        self.contrasts = contrast(len(target_cells))
        self.kernels = {}

        def register(name, prior, nuisance):
            self.kernels[name] = (z @ prior @ z.T + nuisance, z @ prior[:, target_cells])

        if not group:
            # Allow little-varying and polarized respondents to update differently.
            # A new person's component is inferred from their support answers only.
            self.groups = []
            for ix in np.array_split(np.argsort(y_train.std(axis=1), kind="stable"), 3):
                group_fit = Fold(y_train[ix], cells, stories, target_cells, group=True)
                self.groups.append((len(ix) / len(y_train), group_fit))

        # A random intercept and nonnegative slope cannot change population ordering.
        style = np.column_stack((np.ones(6), self.mu - self.mu.mean()))
        projection = style @ np.linalg.pinv(style)
        register("style", projection @ v @ projection, story * same_story)
        register("naive", pool @ k @ pool.T, 0.)
        register("disjoint", v, story * same_story)
        # Direct multi-output ridge retaining exact source item correlations.
        self.kernels["direct"] = (k, k @ pool[target_cells].T)

    def predict(self, name, idx, ratings, strength):
        if name.startswith("mixture"):
            return self.mixture(idx, ratings, strength, name == "mixture_style")
        k, cross = self.kernels[name]
        reg = strength * self.noise * np.eye(len(idx))
        weights = np.linalg.solve(k[np.ix_(idx, idx)] + reg, cross[idx])
        p = self.base + (ratings - self.mean[idx]) @ weights
        if name == "style":
            # Project negative total slopes to a constant prediction.
            negative = p @ (self.base - self.base.mean()) < 0
            p[negative] = p[negative].mean(axis=1, keepdims=True)
        return np.clip(p, 1., 7.)

    def mixture(self, idx, ratings, strength, style_only):
        # A Gaussian likelihood for gating, a validation-tuned ridge for prediction.
        # The style-only control projects each treatment profile onto scale and shift.
        logits, means = [], []
        direction = self.mu - self.mu.mean()
        denom = max(direction @ direction, 1e-12)
        for prior, group in self.groups:
            k, _ = group.kernels["disjoint"]
            observed = k[np.ix_(idx, idx)]
            likelihood = observed + group.noise * np.eye(len(idx))
            diff = ratings - group.mean[idx]
            residual = np.linalg.solve(likelihood, diff.T).T
            logits.append(np.log(prior) - .5*(np.linalg.slogdet(likelihood)[1]
                                              + (residual * diff).sum(axis=1)))
            weights = np.linalg.solve(observed + strength * group.noise * np.eye(len(idx)),
                                      group.v_all[idx])
            pred = group.mu + diff @ weights
            if style_only:
                scale = np.maximum((pred @ direction) / denom, 0.)
                pred = pred.mean(axis=1, keepdims=True) + np.outer(scale, direction)
            means.append(pred[:, self.targets])
        logw = np.stack(logits, axis=0)
        w = np.exp(logw - logw.max(axis=0))
        return np.clip(np.einsum("kn,knt->nt", w / w.sum(axis=0), np.array(means)), 1., 7.)

    def adaptive(self, eligible, n, budget, reveal):
        """Sequential mixture design. reveal(idx) returns one rating per participant."""
        # Dimensions are component, participant, candidate and (where needed) pair.
        def replicate(items):
            return np.repeat(np.stack(items)[:, None], n, axis=1)

        prior, groups = zip(*self.groups)
        logits = replicate(np.log(prior))
        means = replicate([g.mean for g in groups])
        differences = replicate([g.base @ self.contrasts.T for g in groups])
        cov = replicate([g.kernels["disjoint"][0] + g.noise*np.eye(len(self.cells)) for g in groups])
        link = replicate([g.kernels["disjoint"][1] @ self.contrasts.T for g in groups])
        available = np.zeros((n, len(self.cells)), dtype=bool)
        available[:, eligible] = True
        rows = np.arange(n)
        queries, answers = [], []
        for _ in range(budget):
            w = np.exp(logits - logits.max(axis=0))
            w = (w / w.sum(axis=0))[..., None]
            dm = means - (w*means).sum(axis=0)
            dt = differences - (w*differences).sum(axis=0)
            variance = (w * (cov.diagonal(axis1=-2, axis2=-1) + dm**2)).sum(axis=0)
            cross = (w[..., None] * (link + dm[..., None] * dt[:, :, None])).sum(axis=0)
            gain = (cross**2).sum(axis=-1) / np.maximum(variance, 1e-10)
            idx = np.argmax(np.where(available, gain.round(12), -np.inf), axis=1)
            if not np.all(available[rows, idx]):
                raise ValueError("Budget exceeds available questions")
            available[rows, idx] = False
            y = reveal(idx)
            queries.append(idx)
            answers.append(y)
            # Update Gaussian components independently, then their posterior odds.
            residual = y - means[:, rows, idx]
            var = cov[:, rows, idx, idx]
            logits -= .5 * (np.log(var) + residual**2 / var)
            k = cov[:, rows, idx, :]
            td = link[:, rows, idx, :]
            means += (residual / var)[..., None] * k
            differences += (residual / var)[..., None] * td
            beta = (k / var[..., None])[..., None]
            cov -= beta * k[:, :, None, :]
            link -= beta * td[:, :, None, :]
        return np.column_stack(queries), np.column_stack(answers)

    def predict_adaptive(self, queries, answers, strength, style_only=False):
        # Same predictor as for random support, batched by common question sequence.
        p = np.empty((len(queries), len(self.targets)))
        patterns, assignment = np.unique(queries, axis=0, return_inverse=True)
        for i, idx in enumerate(patterns):
            selected = assignment.ravel() == i
            p[selected] = self.mixture(idx, answers[selected], strength, style_only)
        return p

    def greedy(self, name, eligible, budget, strength):
        """Greedy A-optimal design for a future contrast, with no target labels."""
        k, cross = self.kernels[name]
        cov = k + strength * self.noise * np.eye(len(k))
        link = cross @ self.contrasts.T
        available = np.zeros(len(k), dtype=bool)
        available[eligible] = True
        picks = []
        for _ in range(budget):
            # Conditional variance decrease summed over target pairs.
            gain = (link**2).sum(axis=1) / np.maximum(cov.diagonal(), 1e-10)
            i = np.argmax(np.where(available, gain.round(12), -np.inf))
            if not available[i]:
                raise ValueError("Budget exceeds available questions")
            picks.append(i)
            available[i] = False
            coef = cov[:, i] / cov[i, i]
            link -= np.outer(coef, link[i])
            cov -= np.outer(coef, cov[i])
        return np.array(picks)


def personal_ridge(x, ratings, target_x):
    """No other person's responses, fitted priors or tuned penalties."""
    w = np.linalg.solve(x @ x.T + 1.4**2 * np.eye(len(x)), x @ target_x.T)
    return np.clip(4 + (ratings - 4) @ w, 1., 7.)


def matched_permutation(ratings):
    """Swap whole profiles between people with similar observed mean and spread."""
    style = np.column_stack((ratings.mean(axis=1), ratings.std(axis=1)))
    distance = ((style[:, None] - style[None])**2).sum(axis=-1)
    np.fill_diagonal(distance, np.inf)
    return linear_sum_assignment(distance)[1]


def validate(panel, train, dev):
    """Tune on other people and other stories, separately for every outer fold."""
    result = {}
    for a, outer in enumerate(np.unique(panel.story)):
        loss = {k: np.zeros(len(LAMBDAS)) for k in LEARNED}
        count = 0
        rng = np.random.default_rng([SEED, 1, a])
        for inner in np.unique(panel.story[panel.story != outer]):
            src = np.flatnonzero((panel.story != outer) & (panel.story != inner))
            tgt = np.flatnonzero(panel.story == inner)
            if np.bincount(panel.cell[src], minlength=6).min() < 2:
                continue
            fold = Fold(panel.y[np.ix_(train, src)], panel.cell[src], panel.story[src], panel.cell[tgt])
            truth = panel.y[np.ix_(dev, tgt)]
            for _ in range(DEV_DRAWS):
                order = rng.permutation(len(src))
                for b in BUDGETS:
                    idx = order[:b]
                    observed = panel.y[np.ix_(dev, src[idx])]
                    for name in LEARNED:
                        for h, lam in enumerate(LAMBDAS):
                            pred = fold.predict(name, idx, observed, lam)
                            loss[name][h] += np.mean(((pred - truth) @ fold.contrasts.T)**2)
                    count += 1
        if count == 0:
            raise ValueError("No eligible inner validation splits")
        result[str(outer)] = {
            "inner_stories": count // (DEV_DRAWS * len(BUDGETS)),
            "contrast_mse": {k: np.round(v/count, 8).tolist() for k, v in loss.items()},
            "selected": {k: LAMBDAS[int(np.argmin(v))] for k, v in loss.items()},
        }
    return result


def metrics(truth, pred, pairs, base):
    delta, pred_delta = truth @ pairs.T, pred @ pairs.T
    margin = np.sign(delta) * np.sign(np.where(np.abs(pred_delta) < 1e-9, 0., pred_delta))
    dissent = delta * (base @ pairs.T) < 0
    return np.stack([
        ((pred_delta - delta)**2).mean(axis=1),
        ((pred - truth)**2).mean(axis=1),
        ((delta != 0) * (.5 + .5 * margin)).sum(axis=1),
        (delta != 0).sum(axis=1),
        (dissent * (.5 + .5 * margin)).sum(axis=1),
        dissent.sum(axis=1),
    ], axis=-1)


def test_story(panel, fit, test, outer, selected, rng, strict=False):
    src = np.flatnonzero(panel.story != outer)
    tgt = np.flatnonzero(panel.story == outer)
    fold = Fold(panel.y[np.ix_(fit, src)], panel.cell[src], panel.story[src], panel.cell[tgt])
    truth = panel.y[np.ix_(test, tgt)]
    eligible = np.arange(len(src))
    if strict:
        eligible = eligible[~np.isin(fold.cells, fold.targets)]
    budgets = (8,) if strict else BUDGETS
    scores = {}

    def log(budget, name, prediction):
        outcome = metrics(truth, prediction, fold.contrasts, fold.base)
        scores.setdefault((budget, name), []).append(outcome)

    for _ in range(TEST_DRAWS):
        order = rng.permutation(eligible)
        for b in budgets:
            idx = order[:b]
            observed = panel.y[np.ix_(test, src[idx])]
            log(b, "personal_mean", np.broadcast_to(observed.mean(1, keepdims=True), truth.shape))
            log(b, "personal_ridge", personal_ridge(panel.features[src[idx]], observed, panel.features[tgt]))
            for name in LEARNED:
                prediction = fold.predict(name, idx, observed, selected[name])
                log(b, name, prediction)
                if name == "mixture":
                    log(b, "mixture_swap", prediction[matched_permutation(observed)])

    queries, answers = fold.adaptive(eligible, len(test), max(budgets),
                                     lambda ix: panel.y[test, src[ix]])
    for b in budgets:
        for name in ("mixture", "mixture_style"):
            p = fold.predict_adaptive(queries[:, :b], answers[:, :b], selected[name],
                                      style_only=(name == "mixture_style"))
            log(b, name + "_adaptive", p)
        log(b, "population", np.broadcast_to(fold.base, truth.shape))
        for method in ("naive", "disjoint"):
            idx = fold.greedy(method, eligible, b, selected[method])
            observed = panel.y[np.ix_(test, src[idx])]
            p = fold.predict(method, idx, observed, selected[method])
            log(b, method + "_design", p)
            if method == "disjoint":
                log(b, "matched_swap", p[matched_permutation(observed)])
                # Equal elicitation set isolates estimator from design quality.
                for other in ("style", "direct", "naive", "mixture", "mixture_style"):
                    log(b, other + "_same", fold.predict(other, idx, observed, selected[other]))
                log(b, "ridge_same", personal_ridge(panel.features[src[idx]], observed, panel.features[tgt]))
    return {key: np.mean(values, axis=0) for key, values in scores.items()}


def summarize(results):
    raw = np.array(results)
    out = raw.mean(axis=(0, 1))
    return dict(contrast_mse=out[0], rating_rmse=np.sqrt(out[1]),
                order=out[2]/out[3], dissent_order=out[4]/out[5],
                dissent_fraction=out[5]/out[3])


def compare(a, b, people_w, story_w):
    """Positive MSE reductions favor a. The order metric excludes true ties."""
    diff = (b - a)[:, :, 0]
    p = diff.mean(axis=0)
    story = diff.mean(axis=1)
    # Crossed resampling is a sensitivity diagnostic with twelve fixed folds.
    interval = lambda v: np.round(np.quantile(v, [.025, .975]), 6).tolist()
    order_delta = (a[:, :, 2] - b[:, :, 2]).mean(axis=0)
    counts = a[:, :, 3].mean(axis=0)
    return {
        "contrast_mse_reduction": diff.mean(),
        "order_gain": order_delta.sum()/counts.sum(),
        "order_people_interval": interval((people_w @ order_delta)/(people_w @ counts)),
        "people_interval": interval(people_w @ p),
        "crossed_interval": interval(((story_w @ diff)*people_w).sum(axis=1)),
        "people_improved": int(np.sum(p > 0)),
        "stories_improved": int(np.sum(story > 0)),
    }


def evaluate(panel, fit, test, tuning, strict=False):
    stories = np.unique(panel.story)
    collected = {}
    for a, outer in enumerate(stories):
        rng = np.random.default_rng([SEED, 2+int(strict), a])
        scores = test_story(panel, fit, test, outer, tuning[str(outer)]["selected"], rng, strict)
        for key, array in scores.items():
            collected.setdefault(key, []).append(array)
    rng = np.random.default_rng([SEED, 4])
    weights = lambda n: rng.multinomial(n, np.full(n, 1/n), size=NBOOT)/n
    people_w, story_w = weights(len(test)), weights(len(stories))
    outputs = {}
    for b in ((8,) if strict else BUDGETS):
        data = {k: np.stack(v) for (n, k), v in collected.items() if n == b}
        scores = {k: summarize(v) for k, v in data.items()}
        paired = {}
        comparisons = {
            "mixture": ("mixture_style", "style", "disjoint", "direct", "naive",
                        "mixture_swap", "population", "personal_ridge"),
            "mixture_adaptive": ("mixture", "mixture_same", "mixture_style_adaptive",
                                 "disjoint_design", "population", "direct", "naive_design"),
            "disjoint": ("naive", "direct", "population", "style"),
            "disjoint_design": ("naive_design", "disjoint", "matched_swap", "style_same",
                                "direct_same", "naive_same", "population"),
            "personal_ridge": ("personal_mean", "population"),
        }
        for reference, alternatives in comparisons.items():
            paired[reference] = {
                k: compare(data[reference], v, people_w, story_w)
                for k, v in data.items() if k in alternatives
            }
        outputs[str(b)] = {"scores": scores, "paired": paired}
    return outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("validate", "test"))
    args = ap.parse_args()
    panel = load()
    train, dev, test = split(len(panel.y))
    config = dict(seed=SEED, data=SHA256, lambdas=list(LAMBDAS), budgets=list(BUDGETS),
                  dev_draws=DEV_DRAWS, test_draws=TEST_DRAWS,
                  split=[len(train), len(dev), len(test)],
                  experiment_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    tuning_path = ROOT / "validation.json"
    if args.stage == "validate":
        result = validate(panel, train, dev)
        tuning_path.write_text(json.dumps(dict(config=config, folds=result), indent=2)+"\n")
        for name in LEARNED:
            losses = [v["contrast_mse"][name] for v in result.values()]
            print(name, "mean inner validation MSE", np.round(np.mean(losses, axis=0), 4))
        return
    if not tuning_path.exists():
        ap.error("Run the validate stage first")
    saved = json.loads(tuning_path.read_text())
    if config != saved["config"]:
        ap.error("Experiment changed, re-run validation")
    fit = np.concatenate([train, dev])
    output = dict(config=config, bootstraps=NBOOT)
    for label, strict in (("story_holdout", False), ("story_and_person_cell_holdout", True)):
        results = evaluate(panel, fit, test, saved["folds"], strict)
        output[label] = results
        for budget, record in results.items():
            print(label, budget, "contrast_mse / rating_rmse / order / dissent_order / dissent_fraction")
            for name, metrics_out in record["scores"].items():
                print(f"{name:>20}", *(f"{v:.4f}" for v in metrics_out.values()))
    (ROOT / "results.json").write_text(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    main()
