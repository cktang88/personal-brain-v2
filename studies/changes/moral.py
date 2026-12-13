"""Three binary probes to predict a held-out person's within-story contrasts."""
from itertools import combinations
from pathlib import Path
import json

import numpy as np

from brain.contrast import Contrast
from studies.trolley.experiment import SHA256, contrast, load, split

SEED = 120619
PARTITIONS = 12
SHRINK = 8.
DEPTH = 3
BOOTSTRAPS = 5000


def partitions(panel, held, rng):
    """Choose with design data only. Incidence rank ensures all effects estimable."""
    stories = np.unique(panel.story[panel.story != held])
    candidates = list(combinations(stories, 6))
    found = 0
    for index in rng.permutation(len(candidates)):
        estimation = candidates[index]
        source = np.isin(panel.story, estimation)
        probe = ~source & (panel.story != held)
        cells = np.eye(6)[panel.cell[source]]
        intercepts = panel.story[source, None] == estimation
        design = np.column_stack((cells, intercepts))
        # Six treatment and six story effects with one arbitrary overall offset.
        if np.linalg.matrix_rank(design) == 11:
            yield source, probe, design
            found += 1
            if found == PARTITIONS:
                return
    raise ValueError("Too few eligible partitions")


def uniform_risk(model, probes, truth):
    """Exact expectation of squared loss over all unordered triples."""
    triples = np.array(list(combinations(range(model.width), DEPTH)))
    offset = 8 * np.arange(len(triples))
    def codes(x):
        return (x[:, triples] @ np.array([1, 2, 4])) + offset

    bins = len(triples)*8
    train, test = codes(model.x), codes(probes)
    count = np.bincount(train.ravel(), minlength=bins)
    total = np.stack([np.bincount(train.ravel(), np.repeat(col, len(triples)), minlength=bins)
                      for col in model.effects.T], axis=1)
    predictions = (total + model.shrink * model.mean) / (count + model.shrink)[:, None]
    fixed = np.flatnonzero((triples == model.fixed).all(axis=1))[0]
    np.testing.assert_allclose(predictions[test[:, fixed]], model.replay(probes, "fixed")[0],
                               atol=1e-10)
    return np.mean((predictions[test]-truth[:, None])**2, axis=(1, 2))


def assess(reference_probes, reference_effects, test_probes, truth):
    learner = Contrast(reference_probes, reference_effects, depth=DEPTH, shrink=SHRINK)
    predictions = {"pooled": learner.mean, "zero": np.zeros_like(learner.mean)}
    for policy in ("lookahead", "fixed", "greedy"):
        p, order, _ = learner.replay(test_probes, policy)
        if not np.all(np.diff(np.sort(order, axis=1), axis=1) > 0):
            raise ValueError("Repeated a probe")
        predictions[policy] = p
    # Same three columns and same response templates as the fixed interview.
    def with_intercept(x):
        return np.column_stack((np.ones(len(x)), x[:, learner.fixed]))
    coef = np.linalg.lstsq(with_intercept(reference_probes), reference_effects, rcond=None)[0]
    predictions["linear_fixed"] = with_intercept(test_probes) @ coef
    risk = {key: np.mean((p-truth)**2, axis=1) for key, p in predictions.items()}
    risk["random"] = uniform_risk(learner, test_probes, truth)
    # Exact mean under an alternative assignment to any different test person.
    pair_loss = np.mean((predictions["lookahead"][None] - truth[:, None])**2, axis=2)
    np.fill_diagonal(pair_loss, 0.)
    risk["wrong_person"] = pair_loss.sum(axis=1)/(len(truth)-1)
    planning_gain = learner.fixed_objective - learner.planning_loss
    return risk, predictions, planning_gain


def run():
    panel = load()
    train, dev, test = split(len(panel.y))
    reference = np.r_[train, dev]
    stories = np.unique(panel.story)
    designs, by_story, planned, analogue = {}, [], [], []
    for i, held in enumerate(stories):
        target = panel.story == held
        pairs = contrast(target.sum())
        truth = panel.y[np.ix_(test, target)] @ pairs.T
        # A target contrast depends on treatment, with no held story intercept.
        query = pairs @ np.eye(6)[panel.cell[target]]
        history, designs[held], proxy_gain = [], [], []
        rng = np.random.default_rng([SEED, i])
        for source, probe, design in partitions(panel, held, rng):
            assert np.all(source.astype(int) + probe + target == 1)
            transform = np.linalg.pinv(design)[:6].T @ query.T
            reference_effects = panel.y[np.ix_(reference, source)] @ transform
            x = (panel.y[:, probe] > 4).astype(int)
            risk, predictions, selected_gain = assess(x[reference], reference_effects, x[test], truth)
            history.append(risk)
            # Score the frozen interview on the analogous outcome as a diagnostic.
            # These additional ratings never enter the learner or its probe path.
            test_effects = panel.y[np.ix_(test, source)] @ transform
            planned.append(selected_gain)
            proxy_gain.append(np.mean((predictions["fixed"] - test_effects)**2
                                      - (predictions["lookahead"] - test_effects)**2, axis=1))
            designs[held].append(dict(estimation=np.unique(panel.story[source]).tolist(),
                                      probes=np.unique(panel.story[probe]).tolist(),
                                      width=int(probe.sum())))
        analogue.append(np.mean(proxy_gain, axis=0))
        by_story.append({k: np.mean([h[k] for h in history], axis=0) for k in history[0]})

    scores = {k: np.stack([story[k] for story in by_story]) for k in by_story[0]}
    rng = np.random.default_rng([SEED, 17])
    def bootstrap(n):
        return rng.multinomial(n, np.ones(n)/n, size=BOOTSTRAPS)/n
    people_bs, story_bs = bootstrap(len(test)), bootstrap(len(stories))
    def interval(values):
        return np.quantile(values, [.025, .975]).tolist()
    def paired(delta):
        person = delta.mean(axis=0)
        return dict(reduction=person.mean(), people_interval=interval(people_bs @ person),
                    crossed_interval=interval(((story_bs @ delta)*people_bs).sum(axis=1)),
                    people_improved=int((person > 0).sum()),
                    stories_improved=int((delta.mean(axis=1) > 0).sum()))
    return dict(source_sha256=SHA256, reference=len(reference), test=len(test),
                stories=len(stories), partitions=PARTITIONS, seed=SEED, shrink=SHRINK,
                questions=DEPTH, bootstraps=BOOTSTRAPS,
                contrast_mse={k: v.mean() for k, v in scores.items()},
                lookahead_gain={k: paired(v-scores["lookahead"]) for k, v in scores.items()
                                if k != "lookahead"},
                diagnostic_gain_vs_fixed=dict(reference_objective=np.mean(planned),
                                              held_people_analogue=paired(np.stack(analogue))),
                story_mse={s: {k: v[i].mean() for k, v in scores.items()}
                           for i, s in enumerate(stories)},
                designs=designs)


if __name__ == "__main__":
    output = run()
    Path(__file__).with_suffix(".json").write_text(json.dumps(output, indent=2)+"\n")
    print(json.dumps({k: v for k, v in output.items() if k not in ("designs", "story_mse")},
                     indent=2))
