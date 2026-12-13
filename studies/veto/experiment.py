"""Exploratory rule transfer on the original held-out trolley people and stories."""
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from studies.trolley.experiment import (Fold, ROOT, SHA256, SEED, TEST_DRAWS, DEV_DRAWS, NBOOT,
                                        compare, contrast, load, matched_permutation, metrics, split, summarize)
from .rules import Population, profiles

BUDGET = 8
GRID = tuple(product((.25, 1., 4.), (.1, 1., 10.)))
KINDS = ("tradeoff", "veto", "both")


def kernel(training, cells, observed, answers, targets, params):
    """Kernel ridge on the interview, predicting each reference person's cell mean."""
    x = training[:, observed]
    z = np.eye(6)[cells]
    y = (training @ z / z.sum(0))[:, targets]
    base = y.mean(0)
    # Mean squared distance per response in roughly one-SD units.
    k, q = [np.exp(-params[0]*cdist(a, x, "sqeuclidean")/(4*len(observed))) for a in (x, answers)]
    k.flat[::len(k)+1] += params[1]
    return (base + q @ solve(k, y-base, assume_a="pos")).clip(1, 7)


def tune(panel, train, dev, outer, number):
    rng = np.random.default_rng([SEED, 1, number])
    losses = []
    for inner in np.unique(panel.story[panel.story != outer]):
        src = np.flatnonzero((panel.story != outer) & (panel.story != inner))
        tgt = np.flatnonzero(panel.story == inner)
        cells = panel.cell[src]
        if np.bincount(cells, minlength=6).min() < 2:
            continue
        fit = panel.y[np.ix_(train, src)]
        truth = panel.y[np.ix_(dev, tgt)]
        pairs = contrast(len(tgt))
        for _ in range(DEV_DRAWS):
            idx = rng.permutation(len(src))[:BUDGET]
            observed = panel.y[np.ix_(dev, src[idx])]
            preds = [kernel(fit, cells, idx, observed, panel.cell[tgt], pair) for pair in GRID]
            losses.append(np.mean(((np.asarray(preds)-truth) @ pairs.T)**2, axis=(1,2)))
    return GRID[np.argmin(np.mean(losses, axis=0))]


def disagreement(truth, lhs, rhs, pairs):
    """Within-person counts of divergent predictions and their outcomes."""
    y, a, b = (v @ pairs.T for v in (truth, lhs, rhs))
    mask = (a*b < 0) & (np.abs(a) > 1e-9) & (np.abs(b) > 1e-9)
    return np.stack([mask.sum(1), (mask & (a*y > 0)).sum(1), (mask & (b*y > 0)).sum(1)], axis=1)


def exceptions(cells, observed, targets, truth):
    # A history suggesting a strict veto, defined exclusively from observed data.
    intent = cells % 2 == 1
    allow = (observed[:, ~intent] >= 5).sum(axis=1) >= 2
    qualifies = ((intent.sum() >= 3) & (observed[:, intent] <= 3).all(axis=1) & allow)
    held = truth[:, targets % 2 == 1]
    return np.stack([qualifies*held.shape[1],
                     qualifies*(held >= 5).sum(axis=1), qualifies*(held == 4).sum(axis=1)], axis=1)


def evaluate(panel, ref, test, story, number, params, selected, strict, models):
    src = np.flatnonzero(panel.story != story)
    tgt = np.flatnonzero(panel.story == story)
    cells, targets = panel.cell[src], panel.cell[tgt]
    fitting = panel.y[np.ix_(ref, src)]
    fold = Fold(fitting, cells, panel.story[src], targets)
    rng = np.random.default_rng([SEED, 2+int(strict), number])
    eligible = np.flatnonzero(~np.isin(cells, targets)) if strict else np.arange(len(src))
    assert len(eligible) >= BUDGET
    truth = panel.y[np.ix_(test, tgt)]
    scores, conflicts, breaks = {}, {}, []
    for _ in range(TEST_DRAWS):
        idx = rng.permutation(eligible)[:BUDGET]
        observed = panel.y[np.ix_(test, src[idx])]
        predicted = {k: model.infer(cells[idx], observed)[:, targets] for k, model in models.items()}
        baseline = models["both"].prior @ models["both"].expectation
        predicted["both_prior"] = np.broadcast_to(baseline[targets], truth.shape)
        predicted["both_swap"] = predicted["both"][matched_permutation(observed)]
        predicted["rbf"] = kernel(fitting, cells, idx, observed, targets, params)
        for kind in ("direct", "disjoint", "mixture"):
            predicted[kind] = fold.predict(kind, idx, observed, selected[kind])
        predicted["population"] = np.broadcast_to(fold.base, truth.shape)
        for kind, pred in predicted.items():
            result = metrics(truth, pred, fold.contrasts, fold.base)
            scores.setdefault(kind, []).append(result)
            if kind in ("tradeoff", "mixture", "rbf"):
                case = disagreement(truth, predicted["veto"], pred, fold.contrasts)
                conflicts.setdefault(kind, []).append(case)
        breaks.append(exceptions(cells[idx], observed, targets, truth))
    return ({k: np.mean(v, axis=0) for k,v in scores.items()},
            {k: np.sum(v, axis=0) for k,v in conflicts.items()}, np.sum(breaks, axis=0))


def describe(rows, weights):
    data = {k:np.stack([r[0][k] for r in rows]) for k in rows[0][0]}
    def ratio(num, denom):
        point = num.sum()/denom.sum() if denom.sum() else None
        num, denom = weights[0]@num, weights[0]@denom
        valid = denom > 0
        values = num[valid]/denom[valid]
        if not len(values):
            return None
        return dict(fraction=point, people_interval=np.quantile(
            values,[.025,.975]).tolist(), valid_draws=len(values))
    disagreements = {}
    for name in rows[0][1]:
        n, left, right = np.sum([r[1][name] for r in rows], axis=0).T
        disagreements[name] = dict(opposite=int(n.sum()), ties=int((n-left-right).sum()),
                                   veto_correct=int(left.sum()), other_correct=int(right.sum()),
                                   veto_share_strict=ratio(left, left+right))
    n, yes, neutral = np.sum([r[2] for r in rows], axis=0).T
    sizes = dict(eligible=int(n.sum()), participants=int((n>0).sum()), neutral=int(neutral.sum()),
                 exceptions=int(yes.sum()), fraction_positive=ratio(yes, n))
    def paired(a, b):
        comparison = compare(a,b,*weights)
        def crossed(v):
            return ((weights[1] @ v)*weights[0]).sum(1)
        ordering = crossed(a[:,:,2]-b[:,:,2])/crossed(a[:,:,3])
        comparison["order_crossed_interval"] = np.quantile(ordering,[.025,.975]).tolist()
        return comparison
    return dict(scores={k:summarize(v) for k,v in data.items()},
                paired={k:{j:paired(data[k], v) for j,v in data.items() if j != k}
                        for k in (*KINDS, "rbf")},
                opposite_orders=disagreements, apparent_intent_veto=sizes)


def run():
    panel = load()
    train, dev, test = split(len(panel.y))
    tuning = json.loads((ROOT/"validation.json").read_text())
    assert tuning["config"]["data"] == SHA256 and tuning["config"]["seed"] == SEED
    rng = np.random.default_rng([SEED, 4])
    stories = np.unique(panel.story)
    weights = [rng.multinomial(n, np.full(n, 1/n), size=NBOOT)/n for n in (len(test),len(stories))]
    params = {story:tune(panel,train,dev,story,i) for i,story in enumerate(stories)}
    results = dict(seed=SEED, source_sha256=SHA256, people=[len(train),len(dev),len(test)],
                   stories=len(stories), draws=TEST_DRAWS, budget=BUDGET, bootstraps=NBOOT,
                   rbf_parameters=params, program_counts={k:len(profiles(k)[0]) for k in KINDS})
    models = {}
    for story in stories:
        src = np.flatnonzero(panel.story != story)
        fitting = panel.y[np.ix_(np.r_[train,dev],src)]
        models[story] = {k:Population.fit(k,panel.cell[src],fitting) for k in KINDS}
    for strict in (False,True):
        rows = [evaluate(panel, np.r_[train,dev], test, story, i, params[story],
                         tuning["folds"][story]["selected"], strict, models[story])
                for i, story in enumerate(stories)]
        results["exclude_target_cells" if strict else "random"] = describe(rows, weights)
    return results


if __name__ == "__main__":
    output = run()
    Path(__file__).with_name("results.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    for label in ("random","exclude_target_cells"):
        print(label, {k:round(v["contrast_mse"],4) for k,v in output[label]["scores"].items()})
