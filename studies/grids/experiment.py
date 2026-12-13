"""Predict whole missing families on later elicitation occasions.

Run from the project root with python -m studies.grids.experiment.
"""
import argparse
from pathlib import Path
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .source import load, CACHE

# Column positions in the verified, fixed header, excluding the pole text.
ANCHORS = [5, 20]
PEOPLE = [14, 15, 16, 17, 18, 19, 21, 22, 23]
PARTIES = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
COALITIONS = [11, 12, 13]
MEMBERS = np.array([[0, 2], [1, 2], [1, 3]])  # current organizations
BUDGETS = (0, 1, 2, 4, 8)
NOISE = (0.25, 1.0, 4.0, 16.0, 64.0)
TRAIN = 50  # freeze after five interviews
DRAWS = 128


def align(x):
    """Center at 5 and choose the direction using two paid anchor judgments."""
    sign = np.sign(x[:, ANCHORS[0]] - x[:, ANCHORS[1]])
    if np.any(sign == 0):
        raise ValueError("Preference anchors tie")
    return (x - 5) * sign[:, None]


def text_kernels(train_poles, test_poles):
    # Pole order invariant. Fit the vocabulary on earlier texts only.
    def corpus(poles):
        return [" | ".join(sorted(p)) for p in poles]
    encoder = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    old = encoder.fit_transform(corpus(train_poles))
    new = encoder.transform(corpus(test_poles))
    return (old @ old.T).toarray(), (new @ old.T).toarray()


def cue_prior(source, target, text, sim, landmarks=None):
    """Predict from prompt position and wording, then retain out-of-wave errors."""
    position = np.eye(10)[np.arange(len(source)) % 10]
    slot = position @ position.T
    gram = text + slot
    k_test = sim + np.eye(10)[np.arange(len(sim)) % 10] @ position.T
    z = np.c_[source, target]
    if landmarks is not None:
        # A single kernel ridge model with all three predictors.
        a, q = landmarks
        a, q = a - a.mean(axis=0), q - a.mean(axis=0)
        gram += (a @ a.T) / (4. * (len(a)-1))
        k_test += (q @ a.T) / (4. * (len(a)-1))

    def fit(train, cross):
        sub = gram[train][:, train]
        mu = z[train].mean(axis=0)
        return mu + cross[:, train] @ np.linalg.solve(
            sub + np.eye(len(sub)), z[train] - mu)

    future = fit(np.ones(len(z), dtype=bool), k_test)
    errors = np.empty_like(z)
    for w in range(len(z) // 10):
        test = np.arange(len(z)) // 10 == w
        errors[test] = z[test] - fit(~test, gram[test])
    n = source.shape[1]
    return future[:, :n], future[:, n:], errors[:, :n], errors[:, n:]


def schedule(source, target, noise):
    """Choose each landmark for predicted reduction in whole-family MSE."""
    cov = np.cov(np.c_[source, target], rowvar=False)
    n = source.shape[1]
    order = []
    for _ in range(n):
        denom = np.diag(cov)[:n] + noise
        gains = (cov[:n, n:] ** 2).sum(axis=1) / denom
        gains[order] = -np.inf
        q = int(gains.argmax())
        order.append(q)
        cov -= np.outer(cov[:, q], cov[q]) / denom[q]
    return order


def regress(source, target, answers, noise):
    """Fit a map from deviations on the landmarks to deviations on targets."""
    x = source - source.mean(axis=0)
    y = target - target.mean(axis=0)
    gram = x.T @ x + noise * (len(x)-1) * np.eye(x.shape[1])
    return target.mean(axis=0) + (answers - source.mean(axis=0)) @ np.linalg.solve(gram, x.T @ y)


def calibration_only(pred, mu):
    """Closest offset + slope * profile to a model prediction, per row."""
    basis = np.column_stack([np.ones(mu.size), mu])
    return pred @ np.linalg.pinv(basis).T @ basis.T


def distances(source, answers):
    return ((answers[:, None, :] - source[None, :, :]) ** 2).sum(axis=2)


def mixture(source, target, answers, variance):
    sq = distances(source, answers)
    w = np.exp((sq.min(axis=1, keepdims=True) - sq) / (2 * variance))
    return (w @ target) / w.sum(axis=1, keepdims=True)


def tune(source, target):
    """Five leave-one-interview-out folds within the first five waves."""
    folds = np.arange(len(source)) // 10
    losses = np.zeros((len(NOISE), 3))
    for i in np.unique(folds):
        a, b = source[folds != i], target[folds != i]
        q, y = source[folds == i], target[folds == i]
        for j, noise in enumerate(NOISE):
            order = schedule(a, b, noise)
            for k in BUDGETS[1:]:
                sel = order[:k]
                raw = regress(a[:, sel], b, q[:, sel], noise)
                # Use the same noise grid to compare a nonlinear analog learner.
                other = mixture(a[:, sel], b, q[:, sel], noise)
                for m, pred in enumerate((raw, calibration_only(raw, b.mean(axis=0)), other)):
                    losses[j, m] += np.mean((np.clip(pred, -5, 5) - y) ** 2)
    return [NOISE[i] for i in losses.argmin(axis=0)]


def score(pred, truth, profile):
    """All inputs are centered. The diagnostic projection is for scoring only."""
    pred = np.broadcast_to(pred, truth.shape).clip(-5, 5)
    err = pred - truth
    residual = err - calibration_only(err, profile)
    i, j = np.triu_indices(truth.shape[1], k=1)
    actual = truth[:, i] - truth[:, j]
    guess = pred[:, i] - pred[:, j]
    right = (np.sign(guess) * np.sign(actual) + 1) / 2
    wave = np.mean(err.reshape(5, -1)**2, axis=1)
    return {
        "rmse": np.sqrt(np.mean(err**2)),
        "mae": np.mean(abs(err)),
        "shape_rmse": np.sqrt(np.mean(residual**2)),
        "pair_accuracy": right[actual != 0].mean(),
        "wave_rmse": list(np.sqrt(wave)),
    }


def randomized(a, b, q, y, order, noise, prior=0.):
    rng = np.random.default_rng(9833)
    seq = [rng.permutation(a.shape[1]) for _ in range(DRAWS)]
    # Break row-level association between families within each historic wave.
    shuffles = [np.concatenate([rng.permutation(10) + i*10 for i in range(5)])
                for _ in range(DRAWS)]
    stats = {}
    for k in BUDGETS[1:]:
        by_kind = {}
        for name, orders, rows in (
            ("random_landmarks", seq, [np.arange(len(b))] * DRAWS),
            ("shuffled_history_fixed_landmarks", [order]*DRAWS, shuffles),
        ):
            rmses = []
            for indices, permutation in zip(orders, rows):
                sel = indices[:k]
                pred = prior + regress(a[:, sel], b[permutation], q[:, sel], noise)
                rmses.append(np.sqrt(np.mean((np.clip(pred, -5, 5) - y)**2)))
            by_kind[name] = dict(zip(("p10", "median", "p90"), np.quantile(rmses, [.1, .5, .9])))
        stats[k] = by_kind
    return stats


def probe(a, b, q, sim, k, order, noise, mix_noise):
    """q contains *only* the allowed source family. No test targets are passed."""
    sel = order[:k]
    x, answers = a[:, sel], q[:, sel]
    mu = b.mean(axis=0)
    slot = np.arange(len(q)) % 10
    out = {
        "midpoint": np.zeros_like(mu),
        "profile": mu,
        "prompt_position": b.reshape(-1, 10, b.shape[1]).mean(axis=0)[slot],
        "nearest_wording": b[sim.argmax(axis=1)],
    }
    if k:
        out["landmark_mean"] = answers.mean(axis=1, keepdims=True)
        out["nearest_row"] = b[distances(x, answers).argmin(axis=1)]
        out["analog_mixture"] = mixture(x, b, answers, mix_noise)
        out["ridge"] = regress(x, b, answers, noise)
        out["calibration_only"] = calibration_only(out["ridge"], mu)
        # No advance knowledge of which pole the participant prefers.
        out["ridge_without_new_anchors"] = regress(
            np.r_[x, -x], np.r_[b, -b], answers, noise
        )
        out["signed_profile_fit"] = np.sign(answers @ x.mean(axis=0))[:, None] * mu
    return out


def purge_mask(sim, row):
    """Remove same-position and two closest other rows in each early wave."""
    keep = np.ones((5, 10), dtype=bool)
    keep[:, row % 10] = False
    ranks = np.where(keep, sim[row].reshape(5, 10), -np.inf)
    nearest = np.argsort(ranks, axis=1, kind="stable")[:, -2:]
    np.put_along_axis(keep, nearest, False, axis=1)
    return keep.ravel()


def stress(a, b, q, y, sim):
    # Fix a common four-point noise variance here, independent of tuning on
    # the excluded rows. The schedule is recomputed using the retained 35.
    pred, profile, affine = [], [], []
    for i in range(len(q)):
        keep = purge_mask(sim, i)
        x, z = a[keep], b[keep]
        sel = schedule(x, z, 4.)[:4]
        r = regress(x[:, sel], z, q[i:i+1, sel], 4.)
        pred.append(r[0])
        profile.append(z.mean(axis=0))
        affine.append(calibration_only(r, profile[-1])[0])
    def report(values):
        err = np.clip(values, -5, 5) - y
        return {"rmse": np.sqrt(np.mean(err**2)),
                "wave_rmse": list(np.sqrt(np.mean(err.reshape(5, -1)**2, axis=1)))}
    return {"landmarks": report(pred), "profile": report(profile), "affine": report(affine)}


def family(data, text, sim, source, target, compose=False):
    train, test = data[:TRAIN], data[TRAIN:]
    a, q = train[:, source], test[:, source]
    # In the compositional test the model only sees constituent organization
    # labels in training. No historical coalition answers enter even tuning.
    b = train[:, MEMBERS].mean(axis=2) if compose else train[:, target]
    y = test[:, target]
    noise, cal_noise, mix_noise = tune(a, b)
    order = schedule(a, b, noise)
    cal_order = schedule(a, b, cal_noise)
    mixed_order = schedule(a, b, mix_noise)
    profile = b.mean(axis=0)
    prior_a, prior_b, err_a, err_b = cue_prior(a, b, text, sim)
    # Fixed noise so this secondary experiment does not refit on late errors.
    err_order = schedule(err_a, err_b, 4.)
    results = {}
    for k in BUDGETS:
        predictions = probe(a, b, q, sim, k, order, noise, mix_noise)
        predictions["cue_prior"] = prior_b
        if k:
            sel = err_order[:k]
            delta = regress(err_a[:, sel], err_b, (q - prior_a)[:, sel], 4.)
            predictions["joint_ridge"] = cue_prior(
                a, b, text, sim, (a[:, sel], q[:, sel]))[1]
            predictions["cue_correction"] = prior_b + delta
            predictions["cue_affine"] = prior_b + calibration_only(delta, profile)
            cs, ms = cal_order[:k], mixed_order[:k]
            predictions["calibration_retuned"] = calibration_only(
                regress(a[:, cs], b, q[:, cs], cal_noise), profile)
            predictions["mixture_retuned"] = mixture(a[:, ms], b, q[:, ms], mix_noise)
        results[k] = {name: score(pred, y, profile) for name, pred in predictions.items()}
    return {
        "noise_ridge_calibration_mixture": [noise, cal_noise, mix_noise],
        "budgets": results,
        "purged_k4": stress(a, b, q, y, sim),
        "controls": randomized(a, b, q, y, order, noise),
        "cue_controls": randomized(err_a, err_b, q-prior_a, y, err_order, 4., prior_b),
    }


def run(poles, raw):
    data = align(raw)
    text, sim = text_kernels(poles[:TRAIN], poles[TRAIN:])
    return {
        "source": "10.5281/zenodo.15588170",
        "people_count": 1, "train_rows": TRAIN, "future_rows": len(data)-TRAIN,
        "matching_pole_pairs": len(set(map(frozenset, poles[:TRAIN])) &
                                   set(map(frozenset, poles[TRAIN:]))),
        "median_nearest_wording_cosine": np.median(sim.max(axis=1)),
        "organizations_to_people": family(data, text, sim, PARTIES+COALITIONS, PEOPLE),
        "people_to_organizations": family(data, text, sim, PEOPLE, PARTIES+COALITIONS),
        "people_to_unobserved_coalitions": family(data, text, sim, PEOPLE, COALITIONS, True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = run(*load(args.cache))
    def rounded(v):
        if isinstance(v, dict):
            return {k: rounded(z) for k, z in v.items()}
        if isinstance(v, list):
            return [rounded(z) for z in v]
        return round(float(v), 6) if isinstance(v, (float, np.floating)) else v
    report = json.dumps(rounded(results), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
