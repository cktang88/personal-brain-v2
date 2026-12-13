"""One frozen MovieLens catalogue. No test user contributed to the catalogue."""

from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"
DIGEST = "e4a68655d7386b8f95f2f2424b2ff975dfdd15ffd59e0d864a14dca43e99d6ee"
CUT = int(datetime(2015, 1, 1, tzinfo=UTC).timestamp())
SPLIT = int(datetime(2018, 1, 1, tzinfo=UTC).timestamp())
SUPPORT = 12
BUDGETS = (3, 6, 12)


def archive():
    CACHE.mkdir(exist_ok=True)
    path = CACHE / "movies.zip"
    if not path.exists():
        with urlopen(URL, timeout=300) as stream, path.open("wb") as dest:
            copyfileobj(stream, dest)
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Unexpected MovieLens archive")
    return ZipFile(path)


def ratings():
    path = CACHE / "ratings.npy"
    if not path.exists():
        with archive() as z:
            df = pd.read_csv(
                z.open("ml-32m/ratings.csv"),
                dtype={"userId": "i4", "movieId": "i4", "rating": "f4", "timestamp": "i4"},
            )
        np.save(path, df.to_records(index=False))
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    assert len(matrix) == 32000204
    return pd.DataFrame(matrix)


def read():
    with archive() as z:
        t = pd.read_csv(
            z.open("ml-32m/tags.csv"),
            keep_default_na=False,
            dtype={"userId": "i4", "movieId": "i4", "timestamp": "i4"},
        )
        films = pd.read_csv(z.open("ml-32m/movies.csv"), keep_default_na=False).set_index("movieId")
    t["tag"] = (
        t.tag.str.normalize("NFKC").str.casefold().str.strip().str.replace(r"\s+", " ", regex=True)
    )
    r = ratings()
    starts = r.groupby("userId").timestamp.min()
    begins = np.minimum(
        starts,
        t.groupby("userId").timestamp.min().reindex(starts.index, fill_value=2**31 - 1),
    )
    return r, t[t.tag.ne("")].copy(), films, begins


@dataclass
class History:
    who: int
    support: np.ndarray
    scores: np.ndarray
    tags: list
    target: np.ndarray
    labels: np.ndarray
    stamp: int
    future: np.ndarray


def episodes(r, t, begins, catalogue):
    """Later entrants supply either a development or a test history, never both."""
    entrants = begins[begins >= CUT].index.intersection(t.userId.unique())
    tag = t[t.userId.isin(entrants)]
    rate = r[r.userId.isin(entrants) & r.movieId.isin(catalogue)]
    if rate.duplicated(["userId", "movieId"]).any():
        raise ValueError("Expected one rating per person and film")
    g = tag.groupby("userId")
    dev, test = [], []
    lookup = pd.Series(np.arange(len(catalogue)), index=catalogue)
    for u, a in rate.groupby("userId"):
        isdev = begins.loc[u] < SPLIT
        if len(a) < SUPPORT + 12:
            continue
        # Development closes before the first possible test event.
        sub = g.get_group(u)
        if isdev:
            a = a[a.timestamp < SPLIT]
            sub = sub[sub.timestamp < SPLIT]
        if len(sub) < SUPPORT:
            continue
        first = sub.groupby("movieId").timestamp.min()
        source = a[a.movieId.isin(first.index)].copy()
        if len(source) < SUPPORT:
            continue
        source["stamp"] = np.maximum(source.timestamp, source.movieId.map(first))
        source = source.sort_values(["stamp", "movieId"]).iloc[:SUPPORT]
        cutoff = int(source.stamp.iloc[-1])
        # Exclude even a film tagged but not yet rated by this user at cutoff.
        known = sub[sub.timestamp <= cutoff]
        later = a[(a.timestamp > cutoff + 86400) & ~a.movieId.isin(known.movieId)]
        if len(later) < 12:
            continue
        later = later.sort_values(["timestamp", "movieId"]).iloc[:32]
        h = History(
            int(u),
            lookup.loc[source.movieId].to_numpy(copy=True),
            source.rating.to_numpy(float, copy=True),
            [
                sorted(set(known.tag[(known.movieId == m) & (known.timestamp <= stamp)]))
                for m, stamp in zip(source.movieId, source.stamp)
            ],
            lookup.loc[later.movieId].to_numpy(copy=True),
            later.rating.to_numpy(float, copy=True),
            cutoff,
            later.timestamp.to_numpy(copy=True),
        )
        (dev if isdev else test).append(h)
    return dev, test


def library(r):
    a = r[r.timestamp < CUT]
    freq = a.movieId.value_counts()
    # Ordered indices are independent of later ratings and tag entries.
    return freq[freq >= 100].sort_index().index


def fit_reference(r, library):
    """Regularized user + item effects, then truncated SVD on centered residuals."""
    a = r[(r.timestamp < CUT) & r.movieId.isin(library)]
    i = library.get_indexer(a.movieId)
    u = a.userId.to_numpy()
    y = a.rating.to_numpy(dtype=float)
    mu = y.mean()
    cn, cu = np.bincount(i), np.bincount(u)
    item = np.zeros(len(cn))
    for _ in range(8):
        person = np.bincount(u, weights=y - mu - item[i]) / (cu + 8.0)
        item = np.bincount(i, weights=y - mu - person[u]) / (cn + 20.0)
    resid = y - mu - person[u] - item[i]
    scale = np.sqrt(np.bincount(i, weights=resid**2) / cn)
    mat = csr_matrix((resid.astype("f"), (u, i)), shape=(len(cu), len(cn)))
    mat = normalize(mat, axis=0).tocsr()
    _, s, v = randomized_svd(mat, n_components=80, n_iter=4, random_state=452, transpose=False)
    vec = normalize(v.T * s).astype(float)
    return {"cf": vec, "quality": mu + item, "spread": scale, "count": cn}


def reference(r, library):
    path = CACHE / "cf.npz"
    if not path.exists():
        np.savez(path, ids=library.values, **fit_reference(r, library))
    with np.load(path, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["ids"], library)
        return {k: stored[k] for k in stored.files if k != "ids"}


if __name__ == "__main__":
    r, t, m, b = read()
    ids = library(r)
    print(
        "Films", len(ids), "Tag entries", len(t[(t.timestamp < CUT) & t.movieId.isin(ids)]), flush=True
    )
    for rows in episodes(r, t, b, ids):
        print(
            len(rows),
            "people",
            sum(len(h.target) for h in rows),
            "later ratings",
            "median tags",
            np.median([len({v for a in h.tags for v in a}) for h in rows]),
            flush=True,
        )
    print("SVD reference", reference(r, ids)["cf"].shape)


def source():
    """Cache the split privately. Clear .cache after changes to the data logic."""
    import json

    r, t, m, b = read()
    ids = library(r)
    ref = reference(r, ids)
    path = CACHE / "episodes.json"
    if not path.exists():
        batches = episodes(r, t, b, ids)
        path.write_text(
            json.dumps([[vars(h) for h in rows] for rows in batches], default=lambda a: a.tolist())
        )

    def unpack(d):
        for k in ("support", "scores", "target", "labels", "future"):
            d[k] = np.asarray(d[k])
        return History(**d)

    dev, test = ([unpack(d) for d in rows] for rows in json.loads(path.read_text()))
    assert max(max(row.future) for row in dev) < SPLIT
    assert min(b.reindex([x.who for x in test])) >= SPLIT
    assert min(b.reindex([x.who for x in dev])) >= CUT
    assert {h.who for h in dev}.isdisjoint(h.who for h in test)
    for h in dev + test:
        assert set(h.support).isdisjoint(h.target)
        assert np.all(h.future > h.stamp + 86400)
    return t[t.timestamp < CUT].copy(), m.loc[ids], ref, dev, test
