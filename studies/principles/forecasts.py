"""Read frozen semantic predictions. Pass target labels only to calibration or scoring."""
import numpy as np
from brain.principles import Assessment, Contrast, center, regress
from .data import HERE
from .packets import pairings, rules

DEV = 96


def numbers(kind, code, n):
    rows = []
    for b in range(6):
        lines = (HERE/f"{kind}{b}.txt").read_text().strip().splitlines()
        if len(lines) != n:
            raise ValueError(f"Expected {n} rows in {kind}{b}")
        for line in lines:
            key, *a = line.split()
            if key != f"{code}{len(rows):03}":
                raise ValueError(f"Missing or displaced row {key}")
            rows.append(np.asarray(a, float))
    return rows


def read_assessment(row, n, flip):
    if len(row) != 3*n:
        raise ValueError("Unexpected number of alternatives")
    x = Assessment(*row.reshape(3, n))
    return x.swapped() if flip else x


def inputs(cases, kind):
    outputs = numbers(kind, "r" if kind == "rich" else "s", 48)
    for c, vals in zip(cases, outputs, strict=True):
        if len(vals) != len(c.replies) or not np.all((vals >= 1) & (vals <= 100)):
            raise ValueError("Expected one forecast in [1,100] per response")
    return outputs


def history(cases):
    flip = np.random.default_rng(12918).integers(2, size=576)
    rows = numbers("past", "h", 96)
    out = [[] for _ in cases]
    for k, row in enumerate(rows):
        i = (k//96)*48 + k%48
        _, items = cases[i].history[-2+(k//48)%2]
        x = read_assessment(row, len(items), flip[k])
        out[i].append((x, np.asarray([a["score"] for a in items], float)))
    return out


def fit(cases, labels, include_history=True):
    assert len(labels) == DEV
    paired, flip = pairings(cases)
    a = [read_assessment(row, len(c.replies), f)
         for row,c,f in zip(numbers("judge", "s", 48),cases,flip,strict=True)]
    model = Contrast.fit(a[:DEV], labels)
    direct = inputs(cases, "direct")
    preds, coef = {}, {}
    def estimate(name, designs, penalty, swap=None):
        w = regress(designs[:DEV], labels, penalty)
        coef[name] = w.tolist()
        preds[name] = [center(x) @ w for x in designs]
        if swap is not None:
            preds[name+"_swap"] = [center(x) @ w for x in swap]

    preds["flat"] = [np.zeros(len(x.own)) for x in a]
    preds["raw_quality"] = [center(x.quality) for x in a]
    preds["raw_direct"] = [center(y) for y in direct]
    estimate("quality", [x.matrix()[:, :1] for x in a], [1])
    estimate("direct", [x[:, None]/25 for x in direct], [1])
    estimate("any_owner", [x.matrix()[:, :2] for x in a], [1,1])
    estimate("own", [np.c_[x.quality/25, x.own] for x in a], [1,1],
                   [np.c_[x.quality/25, x.foil] for x in a])
    preds["contrast"] = [model.forecast(x) for x in a]
    preds["contrast_swap"] = [model.forecast(x.swapped()) for x in a]
    coef["contrast"] = [model.quality, model.common, model.personal]

    def veto(x):
        return np.c_[x.matrix(), (x.own == -2).astype(float) - (x.foil == -2).astype(float)]
    estimate("veto", [veto(x) for x in a], [1,1,4,4])
    # Same number of model score vectors for the simple average control.
    estimate("blend", [np.c_[x.quality/25, d/25] for x,d in zip(a,direct)], [1,1])
    estimate("blend_contrast", [np.c_[x.matrix(), d/25] for x,d in zip(a,direct)], [1,1,4,1])
    if include_history:
        evidence = np.stack([model.evidence(h) for h in history(cases)])
        def design(j):
            z = a[j].matrix()
            return np.c_[z, z*evidence[j]], np.c_[z, z*evidence[paired[j]]]
        own, other = zip(*(design(j) for j in range(len(a))))
        estimate("behavior", own, [1,1,4,1,1,1], other)
        estimate("generic_behavior", [v[:,[0,1,3,4]] for v in own], [1,1,1,1])
        rich = inputs(cases, "rich")
        preds["raw_rich"] = [center(y) for y in rich]
        estimate("rich", [x[:,None]/25 for x in rich], [1])
        estimate("rich_blend", [np.c_[x, d/25] for x,d in zip(own,rich)], [1,1,4,1,1,1,1])
    return a, preds, coef
