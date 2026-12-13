"""Fit on 2010. Open the 2011 labels only to evaluate fixed predictions."""
import json

import numpy as np

from .data import CACHE, HERE

DRAWS = 10000
SEED = 8917
RIDGE = .05
CLOSE = .1


def by_person(x, counts):
    start = np.cumsum(counts) - counts
    shape = (len(counts),) + (1,) * (x.ndim - 1)
    return np.add.reduceat(x, start, axis=0) / counts.reshape(shape)


def center(x, counts):
    return x - np.repeat(by_person(x, counts), counts, axis=0)


def fit(x, y, counts):
    """Minimize equal-person contrast MSE plus a fixed standardized ridge penalty."""
    weights = np.repeat(1 / (len(counts) * counts), counts)
    x = center(x, counts)
    y = center(y, counts)
    scale = np.maximum(np.sqrt(weights @ x**2), 1e-8)
    z = x / scale
    gram = z.T @ (weights[:, None] * z)
    return np.linalg.solve(gram + RIDGE * np.eye(len(gram)), z.T @ (weights * y)) / scale


def forecasts(train, test):
    y = train["labels"] - train["consensus"]
    predictions = {"consensus": np.zeros_like(test["consensus"])}
    for name, key in [("numeric", None), ("unordered", "real"),
                      ("refit_swap", "swap"), ("full", "real")]:
        def inputs(panel, source):
            if source is None:
                return panel["base"]
            words = panel[source]
            if name == "unordered":
                # First three columns in each transfer mode are attention, rated, tasted.
                words = words[:, [0, 1, 2, 6, 7, 8]]
            return np.column_stack((panel["base"], words))

        beta = fit(inputs(train, key), y, train["counts"])
        predictions[name] = inputs(test, key) @ beta
        if name == "full":
            predictions["matched_swap"] = inputs(test, "swap") @ beta
    return predictions


def pair_scores(actual, consensus, residuals, counts):
    """Equal-person accuracy for observed order on close-consensus pairs."""
    rows = []
    pairs = 0
    start = 0
    for n in counts:
        i, j = np.triu_indices(n, k=1)
        i += start
        j += start
        start += n
        keep = (np.abs(consensus[i] - consensus[j]) <= CLOSE + 1e-12) & (actual[i] != actual[j])
        if not keep.any():
            continue
        i, j = i[keep], j[keep]
        pairs += len(i)
        gap = (consensus[i] - consensus[j])[:, None] + (residuals[i] - residuals[j])
        margin = gap * (actual[i] - actual[j])[:, None]
        rows.append(((margin > 0) + .5 * (margin == 0)).mean(axis=0))
    return np.stack(rows), pairs


def summarize(values, names, higher):
    # Each row of bootstrap weights is one draw shared by all models.
    n = len(values)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=DRAWS)
    means = values.mean(axis=0)
    draws = weights @ values / n
    k = names.index("full")
    out = {}
    for j, name in enumerate(names):
        row = dict(mean=means[j], ci95=np.quantile(draws[:, j], [.025, .975]).tolist())
        if j != k:
            direction = 1 if higher else -1
            diff = direction * (draws[:, k] - draws[:, j])
            row.update(full_gain=direction * (means[k] - means[j]),
                       gain_ci95=np.quantile(diff, [.025, .975]).tolist())
        out[name] = row
    return out


def evaluate(train, test):
    preds = forecasts(train, test)
    names = list(preds)
    residuals = np.column_stack(list(preds.values()))
    y, c, n = test["labels"], test["consensus"], test["counts"]
    errors = center(y - c, n)[:, None] - center(residuals, n)
    mse = by_person(errors**2, n)
    accuracy, pairs = pair_scores(y, c, residuals, n)
    return dict(calibration=json.loads(str(train["diagnostics"])),
                test=json.loads(str(test["diagnostics"])),
                draws=DRAWS, seed=SEED, ridge=RIDGE,
                contrast_mse=summarize(mse, names, False),
                close_pairs=dict(count=pairs, people=len(accuracy), max_gap=CLOSE,
                                 accuracy=summarize(accuracy, names, True)))


if __name__ == "__main__":
    with np.load(CACHE / "panel2010.npz") as train, np.load(CACHE / "panel2011.npz") as test:
        result = evaluate(train, test)
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (HERE / "metrics.json").write_text(report)
    print(report)
