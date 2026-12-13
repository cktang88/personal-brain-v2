"""Measurement audit only. No learner, estimates for training, or individual outputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from brain.data import fetch, load
from studies.frontier.panel import fetch as fetch_wave
from studies.reversals.run import Repeated

HERE = Path(__file__).resolve().parent


def ratings():
    panel = load("twin")
    idx = panel.people("test")
    rep = Repeated(panel)
    ids = pd.read_csv(fetch("twin.csv"), usecols=["pid"]).pid.to_numpy()
    late = pd.read_csv(fetch_wave("wave4_response.csv"),
                       usecols=["pid", *rep.names]).set_index("pid", verify_integrity=True)
    y = np.stack([panel.answers[np.ix_(idx, panel.columns("test")[rep.cols])],
                  late.loc[ids[idx], rep.names].to_numpy(float)], axis=2)
    if y.shape != (458, 10, 2) or not np.isin(y, np.arange(1, 6)).all():
        raise ValueError("Expected complete 1–5 policy ratings on both occasions")
    d = y[:, rep.i] - y[:, rep.j]
    same = d[:, :, 0] * d[:, :, 1] > 0
    np.testing.assert_array_equal(same * np.sign(d[:, :, 0]), rep.stable)
    return y


def anova(y):
    """Balanced random p × i × o ANOVA. Return untruncated moment estimates."""
    if y.ndim != 3 or min(y.shape) < 2 or not np.isfinite(y).all():
        raise ValueError("A complete crossed design with at least two levels per facet is required")
    p, i, o = y.shape
    # Orthogonal effects. Missing axes are retained with size 1.
    z = y - y.mean()
    a, b, c = [z.mean(axis=k, keepdims=True) for k in [(1, 2), (0, 2), (0, 1)]]
    ab = z.mean(2, keepdims=True) - a - b
    ac = z.mean(1, keepdims=True) - a - c
    bc = z.mean(0, keepdims=True) - b - c
    e = z - a - b - c - ab - ac - bc
    effects = dict(p=a, i=b, o=c, pi=ab, po=ac, io=bc, pio=e)
    df = {key: int(np.prod([size - 1 for size in effect.shape if size > 1]))
          for key, effect in effects.items()}
    ms = {key: float((effect**2).mean() * y.size / df[key]) for key, effect in effects.items()}
    error = ms["pio"]
    components = dict(
        p=(ms["p"] - ms["pi"] - ms["po"] + error) / (i * o),
        i=(ms["i"] - ms["pi"] - ms["io"] + error) / (p * o),
        o=(ms["o"] - ms["po"] - ms["io"] + error) / (p * i),
        pi=(ms["pi"] - error) / o,
        po=(ms["po"] - error) / i,
        io=(ms["io"] - error) / p,
        pio=error,
    )
    return df, ms, components


def decision(v, n_items, n_occasions):
    """Extrapolate reliability of a mean when both facets are random."""
    if n_items < 1 or n_occasions < 1:
        raise ValueError("Both facet sizes must be positive")
    w = {k: max(value, 0.) for k, value in v.items()}
    a, b = n_items, n_occasions
    rel = w["pi"]/a + w["po"]/b + w["pio"]/(a*b)
    absolute = rel + w["i"]/a + w["o"]/b + w["io"]/(a*b)
    return dict(relative_G=w["p"]/(w["p"]+rel), absolute_phi=w["p"]/(w["p"]+absolute))


def double_center(y):
    return (y - y.mean(1, keepdims=True) - y.mean(0, keepdims=True)
            + y.mean((0, 1), keepdims=True))


def profiles(y):
    """Retest association at three resolutions. Two occasions are required."""
    def rho(z):
        return float(np.corrcoef(z.reshape(-1, 2).T)[0, 1])
    z = double_center(y)
    paired = 2*(z[:, :, 0]*z[:, :, 1]).sum() / (z*z).sum()
    # Midranks of each person's ten ratings. Preserve ties on the original scale.
    x = y[:, :, None, :] - y[:, None, :, :]
    ranks = (x > 0).sum(2) + .5*(x == 0).sum(2)
    return dict(
        mean_retest_r=rho(y.mean(1)),
        pooled_profile_r=rho(z),
        single_profile_G=float(paired),
        ordinal_profile_r=rho(double_center(ranks)),
    )


def outcomes(y):
    """Per-person counts over every unordered pair, including ties."""
    i, j = np.triu_indices(y.shape[1], 1)
    d = y[:, i] - y[:, j]
    product = d[:, :, 0] * d[:, :, 1]
    return dict(
        same_strict=(product > 0).sum(1),
        opposite_strict=(product < 0).sum(1),
        tied_once=((d == 0).sum(2) == 1).sum(1),
        tied_twice=(d == 0).all(2).sum(1),
        any_tie=(product == 0).sum(1),
    )


def study(y, draws=3000, seed=6241):
    """Refit on resampled entire people. Intervals conditional on policies and waves."""
    if y.ndim != 3 or y.shape[2] != 2:
        raise ValueError("Paired repeated ratings required")
    n, k, o = y.shape
    df, ms, v = anova(y)
    total = n * k * (k - 1) // 2
    counts = outcomes(y)

    def statistics(z, components, ix):
        rates = {key: float(values[ix].sum()/total) for key, values in counts.items()}
        return dict(**profiles(z), **decision(components, k, 1), **rates,
                    same_given_both_strict=rates["same_strict"] /
                    (rates["same_strict"] + rates["opposite_strict"]),
                    exact_rating=float((z[:, :, 0] == z[:, :, 1]).mean()))

    points = statistics(y, v, slice(None))
    boot = {key: [] for key in points}
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        ix = rng.integers(n, size=n)
        z = y[ix]
        for key, value in statistics(z, anova(z)[2], ix).items():
            boot[key].append(value)
    return dict(
        people=n, items=k, occasions=o, draws=draws, seed=seed,
        df=df, mean_square=ms, variance_components=v,
        decision_study=[dict(items=i, occasions=t, **decision(v, i, t))
                        for i, t in ((1, 1), (5, 1), (k, 1), (k, 2), (2*k, 1))],
        total_pairs=total, counts={key: int(values.sum()) for key, values in counts.items()},
        results={key: dict(estimate=point, people_ci95=np.quantile(boot[key], [.025, .975]).tolist())
                 for key, point in points.items()},
    )


if __name__ == "__main__":
    report = study(ratings())
    text = json.dumps(report, indent=2, allow_nan=False)
    (HERE/"reliability.json").write_text(text+"\n")
    print(text)
