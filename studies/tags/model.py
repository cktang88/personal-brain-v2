"""A viewer supplies candidate concepts. Predict their effect at a new film."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


class Catalogue:
    def __init__(self, t, m, ref):
        self.cf = ref["cf"]
        self.quality = ref["quality"]
        self.spread = ref["spread"]
        self.count = np.log1p(ref["count"])
        self.genre = m.genres.str.get_dummies("|").to_numpy(float)
        self.genre = normalize(self.genre)
        self.year = m.title.str.extract(r"\((\d{4})\)$")[0].astype(float).fillna(1990.0).to_numpy()
        tags = t[t.movieId.isin(m.index)].drop_duplicates(["userId", "movieId", "tag"])
        self.words = pd.Index(tags.tag.unique())
        codes = self.words.get_indexer(tags.tag)
        mat = csr_matrix(
            (np.ones(len(tags)), (m.index.get_indexer(tags.movieId), codes)),
            shape=(len(m), len(self.words)),
        )
        self.tags = mat
        self.frequency = np.asarray(mat.sum(1)).ravel()
        self.vectors = normalize(mat.sqrt())
        self.contents = normalize(
            self.vectors.multiply(np.log(1 + len(m) / (2 + mat.getnnz(axis=0)))[None, :]).tocsr()
        )
        # Independent catalogue film centroid of each possible concept.
        self.concept = normalize(self.vectors.T @ self.cf)
        self.lex = HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 4),
            lowercase=True,
            n_features=2**19,
            alternate_sign=False,
        )
        terms = self.lex.transform(self.words)
        self.surfaces = normalize(self.vectors @ terms)
        self.future_ids = m.index.to_numpy()

    def similarity(self, s, q):
        ids = np.r_[s, q]

        def dot(a):
            x = a[ids] @ a[s].T
            return x if isinstance(x, np.ndarray) else x.toarray()

        age = np.exp(-np.abs(self.year[ids, None] - self.year[s]) / 12.0)
        return [dot(self.cf), dot(self.contents), dot(self.genre), age]

    def activation(self, tags, q):
        """The query contributes only its old community attributes."""
        words = sorted({w for row in tags for w in row})
        j = self.words.get_indexer(words)
        active = j >= 0
        # Jointly normalize each private use, limiting the effect of bulk tagging.
        code = {word: k for k, word in enumerate(words)}
        z = np.zeros((len(tags), len(words)))
        for k, row in enumerate(tags):
            z[k, [code[t] for t in row]] = 1.0
        exact = np.zeros((len(q), len(words)))
        exact[:, active] = self.tags[q][:, j[active]].toarray() > 0
        precise = np.zeros_like(exact)
        precise[:, active] = self.vectors[q][:, j[active]].toarray()
        semantic = (self.surfaces[q] @ self.lex.transform(words).T).toarray()
        collaborative = np.zeros_like(exact)
        collaborative[:, active] = self.cf[q] @ self.concept[j[active]].T
        return normalize(z), (exact, precise, semantic, collaborative)


def support(cat, h, k):
    s = h.support[:k]
    y = h.scores[:k] - cat.quality[s]
    bias = y.sum() / (k + 2.0)
    return s, bias, y - bias


def numeric(cat, h, k):
    """Rating-only plus independent community descriptions and collaborative information."""
    s, bias, y = support(cat, h, k)
    q = h.target
    quality = cat.quality[q]
    prior = quality + bias
    raw = [
        quality,
        cat.spread[q],
        cat.count[q],
        cat.year[q] / 10.0,
        np.log1p(cat.frequency[q]),
        (quality - 3.5) * bias,
        (quality - 3.5) * h.scores[:k].std(),
    ]
    ks = cat.similarity(s, q)
    # Additive and product kernels permit different notions of relatedness.
    mix = 0.5 * ks[0] + 0.25 * ks[1] + 0.2 * ks[2] + 0.05 * ks[3]
    features = []
    for g in [*ks, mix, ks[0] ** 2, ks[0] * ks[1]]:
        sim = g[k:]
        features.extend([sim.mean(1), sim.max(1), sim @ y / k, sim @ abs(y) / k])
        for reg in (0.3, 3.0):
            features.append(sim @ np.linalg.solve(g[:k] + reg * np.eye(k), y))
    cf = ks[0][k:] @ np.linalg.solve(ks[0][:k] + np.eye(k), y)
    genre = np.sum(cat.genre[s], axis=0)
    new = ((cat.genre[q] > 0) & (genre == 0)).any(1)
    return prior, cf, np.stack(raw + features, axis=1), new


def private(cat, h, k, q, rotate=False):
    """Assess personal salience and signed deviations from a content prediction."""
    s, _bias, y = support(cat, h, k)
    tags = h.tags[:k]
    if rotate:
        tags = tags[1:] + tags[:1]
    z, attrs = cat.activation(tags, q)
    ks = cat.similarity(s, q)
    mix = 0.5 * ks[0] + 0.25 * ks[1] + 0.2 * ks[2] + 0.05 * ks[3]
    reg = np.linalg.inv(mix[:k] + np.eye(k))
    weights = reg @ y
    unsigned = []
    signed = []
    for a in attrs:
        # Unsigned: any personal mention, independent of liking the exemplar.
        similarity = a @ z.T
        unsigned.extend([similarity.mean(1), similarity.max(1)])
        # The private kernel's support matrix explicitly records the person's
        # attribution, even when the community misses it for that exemplar.
        # Conditional derivative of k_q (K + I)^-1 y when adding this kernel.
        derivative = (similarity - (mix[k:] @ reg @ z) @ z.T) @ weights
        signed.extend([similarity @ y / k, derivative])
    # Community labels absent: transfer via a product of similarities to
    # films the viewer grouped together, allowing a private meaning by example.
    count = z.sum(0).clip(1.0)
    cluster = z / count @ z.T
    learned = mix[k:] @ cluster
    unsigned.extend([learned.mean(1), learned.max(1)])
    signed.extend([learned @ y / k, (learned - mix[k:] @ reg @ cluster) @ weights])
    return np.stack(unsigned, axis=1), np.stack(signed, axis=1), attrs[0].any(1)


def center(x):
    return x - x.mean(0)


class Ridge:
    """Equal-person ridge on contrasts with source-only standardization."""

    def __init__(self, x, y, penalty):
        self.sd = x.std(0).clip(0.0001)
        a = x / self.sd
        self.w = np.linalg.solve(a.T @ a / len(a) + penalty * np.eye(a.shape[1]), a.T @ y / len(a))

    def __call__(self, x):
        return x / self.sd @ self.w


def tune(design, labels):
    """All inputs are development users. Hold out entire people in every fold."""
    x = np.concatenate([center(z) / np.sqrt(len(z) - 1) for z in design])
    y = np.concatenate([center(z) / np.sqrt(len(z) - 1) for z in labels])
    fold = np.repeat(np.random.default_rng(412).permutation(len(design)) % 4, [len(z) for z in design])
    losses = {}
    for penalty in (1.0e-5, 1.0e-4, 1.0e-3, 0.01, 0.1, 1.0):
        cv = np.empty_like(y)
        for i in range(4):
            idx = fold == i
            cv[idx] = Ridge(x[~idx], y[~idx], penalty)(x[idx])
        losses[penalty] = float(np.square(cv - y).sum() / len(labels))
    pick = min(losses, key=losses.get)
    return Ridge(x, y, pick), {"penalty": pick, "cv": losses}
