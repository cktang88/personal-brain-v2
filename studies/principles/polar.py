"""Exploratory attribution of relative score error on the frozen PRISM panel."""
import json

import numpy as np

from brain.principles import center
from .behavioral import transfer
from .data import HERE, panel
from .forecasts import DEV, fit
from .metrics import bootstrap
from .packets import pairings
from .run import additional


COMPARISONS = [
    ("direct", "direct_wrong_frozen"),
    ("rich", "direct"),
    ("stack", "rich"),
    ("contrast", "contrast_swap"),
]


def polar(x):
    z = center(x)
    if np.ptp(x) == 0:
        return 0., np.zeros_like(z)
    radius = np.linalg.norm(z)
    return radius, z / radius


def person(y, main, base):
    """Positive reductions favor main. Cosines require nonzero centered vectors."""
    y, main, base = (np.asarray(v, float) for v in (y, main, base))
    if (y.ndim != 1 or len(y) < 2 or main.shape != y.shape or base.shape != y.shape
            or not np.isfinite([y, main, base]).all()):
        raise ValueError("Expected matching finite vectors with at least two options")
    h, target = polar(y)
    a, u = polar(main)
    b, v = polar(base)
    aligned = bool(h and a and b)

    # A flat prediction has no direction. Borrow the other direction for swaps
    # only, so the entire change is attributed to spread in this case.
    def loss(radius, direction):
        return np.mean((h * target - radius * direction)**2)

    start = loss(b, v)
    end = loss(a, u)
    spread_first = loss(a, v if b else u)
    direction_first = loss(b, u if a else v)
    spread = ((start - spread_first) + (direction_first - end)) / 2
    direction = ((start - direction_first) + (spread_first - end)) / 2

    i, j = np.triu_indices(len(y), 1)
    truth, left, right = (np.sign(x[i] - x[j]) for x in (y, main, base))
    opposed = left * right < 0
    decisive = opposed & (truth != 0)
    return dict(
        mse_reduction=start - end, spread=spread, direction=direction,
        cosine_main=u @ target if aligned else np.nan,
        cosine_base=v @ target if aligned else np.nan,
        cosine_gain=(u - v) @ target if aligned else np.nan,
        forecast_cosine=u @ v if a and b else np.nan,
        order_unchanged=np.mean(left == right),
        dissent_accuracy=np.mean(left[decisive] == truth[decisive]) if decisive.any() else np.nan,
        flat_main=int(a == 0), flat_base=int(b == 0),
        comparisons=len(i), opposed=int(opposed.sum()), decisive=int(decisive.sum()),
        wins=int(np.sum(decisive & (left == truth))),
    )


def compare(targets, main, base, pairs):
    pairs = np.asarray(pairs)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or
            not np.array_equal(np.sort(pairs.ravel()), np.arange(len(targets)))):
        raise ValueError("Expected disjoint pairs covering all people")
    rows = [person(*row) for row in zip(targets, main, base, strict=True)]
    result = {}
    for key in rows[0]:
        values = np.array([row[key] for row in rows])
        if values.dtype.kind == "i":
            result[key] = int(values.sum())
        else:
            result[key] = bootstrap(values, pairs)
            if key in ("cosine_gain", "forecast_cosine", "dissent_accuracy"):
                valid = np.isfinite(values)
                result[key + "_people"] = int(valid.sum())
                result[key + "_pairs"] = int(valid[pairs].any(axis=1).sum())
    return result


def main():
    cases, other = panel()
    partners, _ = pairings(cases)
    labels = [c.scores for c in cases[:DEV]]
    cards, predictions, weights = fit(cases, labels)
    local, _ = transfer(cases, other, partners)
    predictions.update(local)
    additional(cases, cards, labels, predictions, weights, partners)
    targets = [c.scores for c in cases[DEV:]]
    pairs = [(i, j) for i, j in enumerate(partners[DEV:] - DEV) if i < j]
    out = dict(people=len(targets), pairs=len(pairs),
               all_tied=sum(int(np.ptp(y) == 0) for y in targets))
    for a, b in COMPARISONS:
        out[f"{a} over {b}"] = compare(targets, predictions[a][DEV:], predictions[b][DEV:], pairs)
    (HERE / "polar.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
