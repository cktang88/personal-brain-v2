"""Exploratory transfer from historical taggers to later entrants."""

import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from .data import CUT, HERE, SUPPORT, ratings, source
from .experiment import features, person, summary
from .model import Catalogue, support, tune


class Neighbors:
    """Index historical viewers by tagged films and vocabulary."""

    def __init__(self, t, m, ref, r):
        t = t[(t.timestamp < CUT) & t.movieId.isin(m.index)]
        t = t.drop_duplicates(["userId", "movieId", "tag"])
        self.users = pd.Index(t.userId.unique())
        self.words = pd.Index(t.tag.unique())
        a = r[(r.timestamp < CUT) & r.movieId.isin(m.index) & r.userId.isin(self.users)]
        u = self.users.get_indexer(a.userId)
        i = m.index.get_indexer(a.movieId)
        y = a.rating.to_numpy() - ref["quality"][i]
        n = len(self.users)
        bias = np.bincount(u, y, minlength=n) / (8 + np.bincount(u, minlength=n))
        self.resid = csr_matrix((y - bias[u], (i, u)), shape=(len(m), n))
        self.observed = self.resid.copy()
        self.observed.data[:] = 1.0
        u = self.users.get_indexer(t.userId)
        i = m.index.get_indexer(t.movieId)
        j = self.words.get_indexer(t.tag)
        direction = np.asarray(self.resid[i, u]).ravel()
        self.index = []
        for col, size, value in [
            (i, len(m), None),
            (i, len(m), direction),
            (j, len(self.words), None),
            (j, len(self.words), direction),
        ]:
            mat = csr_matrix((np.ones(len(u)), (u, col)), shape=(n, size))
            idf = np.log1p(n / (1 + mat.getnnz(axis=0)))
            if value is None:
                mat.data[:] = 1.0
            else:
                mat = csr_matrix((value, (u, col)), shape=(n, size))
            self.index.append(normalize(mat.multiply(idf)).tocsc())

    def blocks(self, cat, h, rotate=False):
        s, _, residual = support(cat, h, SUPPORT)
        tags = h.tags[:SUPPORT]
        if rotate:
            tags = tags[1:] + tags[:1]
        i, j = zip(*[(i, w) for i, row in enumerate(tags) for w in row])
        words = self.words.get_indexer(j)
        good = words >= 0
        subset = self.resid[h.target]
        observed = self.observed[h.target]
        x = []
        for mat, idx, value in zip(
            self.index,
            [s, s, words[good], words[good]],
            [np.ones(len(s)), residual, np.ones(good.sum()), residual[list(i)][good]],
        ):
            weight = mat[:, idx] @ value
            weight /= max(np.linalg.norm(weight), 1.0e-8)
            mass = observed @ abs(weight)
            x.extend([subset @ weight / (1 + mass), np.log1p(mass)])
        return np.column_stack(x[:4]), np.column_stack(x[4:])


def run():
    t, m, ref, dev, test = source()
    cat = Catalogue(t, m, ref)
    pool = Neighbors(t, m, ref, ratings())
    print("Indexed", len(pool.users), "historical taggers", flush=True)

    def design(h, controls=False):
        base, _, x, _, _ = features(cat, h, SUPPORT)
        films, words = pool.blocks(cat, h)
        base_films = np.c_[x["ratings"], films]
        d = {
            "ratings": x["ratings"],
            "films": base_films,
            "unsigned": np.c_[base_films, words[:, :2]],
            "words": np.c_[base_films, words],
            "original": x["signed"],
        }
        if controls:
            _, rotated = pool.blocks(cat, h, rotate=True)
            d["rotate"] = np.c_[base_films, rotated]
        return base, d

    batch = [design(h) for h in dev]
    y = [h.labels - base for h, (base, _) in zip(dev, batch)]
    models, tuning = {}, {}
    for name in batch[0][1]:
        x = [d[name] for _, d in batch]
        w, tuning[name] = tune(x, y)
        models[name] = w, np.mean([(a - w(b)).mean() for a, b in zip(y, x)])
    rows = []
    for h in test:
        base, x = design(h, controls=True)
        scores = {"population": cat.quality[h.target]}
        for name, (w, b) in models.items():
            scores[name] = base + w(x[name]) + b
        w, b = models["words"]
        scores["rotate"] = base + w(x["rotate"]) + b
        rows.append(person(h.labels, scores, np.ones(len(base), bool)))
    results = summary(rows, "words", ("ratings", "films", "original", "unsigned", "rotate"))
    report = {"historical_taggers": len(pool.users), "tuning": tuning, "results": results}
    print(results["contrast"])
    (HERE / "retrieval.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
