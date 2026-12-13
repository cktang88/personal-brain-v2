"""Keep the interview useful when the next application is unknown."""
import numpy as np

from .design import _plan
from .model import center


def ranking_bank(answers):
    """Each cell says how a question ranks against this person's other answers.

    Ties and missing comparisons cast no vote. A constant personal offset, or
    any strictly increasing change of scale, has no effect on a complete row.
    """
    a = np.asarray(answers, float)
    rows = []
    for x in np.array_split(a, max(1, len(a)//64)):
        diff = np.sign(x[:, :, None] - x[:, None, :])
        rows.append(np.nansum(diff, axis=2) / np.isfinite(diff).sum(2).clip(1))
    return np.vstack(rows)


def coverage(answers, count, rank=True):
    """Reduce error on within-person ranks, guarding against redundant themes.

    Fit an ordered design once for all people. Split agreement estimates
    within the source cohort. Raw coverage is the standard predictive-variance
    design, using the whole source bank as the prediction target.
    """
    _, x = center(answers)
    x /= x.std(0).clip(.01)
    y = x
    if rank:
        _, r = center(ranking_bank(answers))
        # Discount large eigenvalues so ten near-repetitions of one opinion
        # have less influence than ten independent distinctions. Add a floor
        # equal to average variance to avoid amplifying tiny noise directions.
        e,v = np.linalg.eigh(r.T @ r / len(r))
        y = r @ (v / np.sqrt(np.maximum(e,0.) + e.mean().clip(1e-6)))
    xx, xy = [], []
    for z in np.array_split(np.random.default_rng(921).permutation(len(x)),2):
        a, b = x[z]-x[z].mean(0), y[z]-y[z].mean(0)
        xx.append(a.T @ a / len(z) + .35*np.eye(x.shape[1]))
        xy.append(a.T @ b / len(z))
    return _plan(np.stack(xx), np.stack(xy), count)
