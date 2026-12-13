"""Frozen, independent product evidence and transport of a person's review signals."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge
from sklearn.utils.extmath import randomized_svd

from .cohort import ASPECTS, N_HISTORY
from .data import read_text


def normalized(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-7)


def prepare_evidence(ref):
    """Only reference accounts before the split date contribute to this function."""
    codes, items = pd.factorize(ref["item"], sort=True)
    people, accounts = pd.factorize(ref.person)
    n = len(items)
    scores = ref[["overall", *ASPECTS]].to_numpy(np.float32) / 2
    n_item = np.bincount(codes)
    membership = csr_matrix((np.ones(len(ref), np.float32), (codes, np.arange(len(ref)))))
    means = (membership @ scores) / n_item[:, None]
    error = scores[:, 0] - means[codes, 0]
    offset = np.bincount(people, weights=error) / (np.bincount(people) + 8)
    collaborative = csr_matrix(((error - offset[people]).astype(np.float32), (codes, people)),
                               shape=(n, len(accounts)))
    collaborative = collaborative.multiply((n_item + 50.)[:, None] ** -0.5).tocsr().astype(np.float32)
    # A word can transfer through common liking even if different vocabulary is used.
    # These axes come entirely from independent raters' deviations on shared items.
    axes, _, _ = randomized_svd(collaborative, n_components=48, random_state=117, n_iter=6)
    embedding = normalized(axes)

    articles = ref.groupby("item").tail(12)
    idx = items.get_indexer(articles["item"])
    vectorizer = CountVectorizer(binary=True, stop_words="english", dtype=np.float32,
                                 max_features=3000, min_df=80, token_pattern=r"(?u)\b[a-z]{3,}\b")
    words = vectorizer.fit_transform(read_text(articles))
    freq = np.asarray(words.mean(axis=0)).ravel()
    pooling = csr_matrix(((1 / np.bincount(idx)[idx]).astype(np.float32), (idx, np.arange(len(idx)))))
    prevalence = (pooling @ words).toarray()
    scale = np.sqrt(freq * (1 - freq) + .02)
    prevalence -= freq
    prevalence /= scale
    # Learn a context score with other people's product-relative ratings.
    # Coefficients are recomputed independently for each forecast date.
    local_y = articles.overall.to_numpy() / 2 - means[idx, 0]
    context = Ridge(alpha=200, solver="lsqr", tol=1e-4).fit(words, local_y).coef_
    return items, means, n_item, collaborative, embedding, axes, vectorizer, prevalence, scale, context


# Only polarity cues are specified. Objects of the cues come from the current corpus.
CUES = {
    "too": -1, "overly": -1, "excessive": -1, "overwhelming": -1, "excessively": -1,
    "lacks": 1, "lacking": 1, "missing": 1, "insufficient": 1, "more": 1,
    "love": 2, "enjoy": 2, "enjoyed": 2, "favorite": 2, "wonderful": 2, "perfect": 2,
    "delicious": 2, "excellent": 2, "hate": -2, "dislike": -2, "unpleasant": -2,
    "awful": -2, "harsh": -2, "disappointing": -2, "annoying": -2,
}
NEGATION = {"not", "never", "isn't", "wasn't", "don't", "didn't", "no", "nothing"}
SENTENCES = re.compile(r"[.!?;\n]|\b(?:but|however|although|despite)\b")
TOKENS = re.compile(r"[a-z]+(?:'[a-z]+)?")


def directed(sentences, vocabulary, coefficients):
    """Build three local word channels, keeping the direction of each mention."""
    rows = [([], [], []) for _ in range(3)]
    for doc, text in enumerate(sentences):
        for sentence in SENTENCES.split(text):
            tokens = TOKENS.findall(sentence)
            ids = [vocabulary.get(t) for t in tokens]
            for k, t in enumerate(tokens):
                if t in CUES:
                    cue = CUES[t]
                    if t == "more" and not {"wish", "wanted", "prefer", "needs", "use", "bit", "need"}.intersection(tokens[max(0, k-5):k]):
                        continue
                    sign = 1 if cue > 0 else -1
                    if NEGATION.intersection(tokens[max(0, k-2):k]):
                        if abs(cue) == 1:
                            continue
                        sign *= -1
                    indices, columns, vals = rows[abs(cue)-1]
                    for j in ids[k+1:k+6]:
                        if j is not None:
                            indices.append(doc)
                            columns.append(j)
                            vals.append(sign)
                            break
                j = ids[k]
                if j is not None:
                    # Learn whether the context around this mention is typically
                    # associated with a better or worse than expected review.
                    left = ids[max(0, k-4):k]
                    right = ids[k+1:k+5]
                    val = sum(coefficients[w] for w in left + right if w is not None and w != j)
                    if val != 0:
                        indices, columns, vals = rows[2]
                        indices.append(doc)
                        columns.append(j)
                        vals.append(val)
    shape = (len(sentences), len(vocabulary))
    return [csr_matrix((value, (row, col)), shape=shape, dtype=np.float32) for row, col, value in rows]


def text_signals(rows, vec, scale, context):
    docs = list(read_text(rows))
    bag = vec.transform(docs)
    quantity, opinion, affect = directed(docs, vec.vocabulary_, context)
    signals = {}
    for name, matrix in zip(["attention", "quantity", "opinion", "context"], [bag, quantity, opinion, affect]):
        length = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel() + 1e-5)
        signals[name] = matrix.multiply((1 / length)[:, None]).multiply(1 / scale).tocsr()
    return signals


def transfer(signals, h, t, axes, latent_words, prevalence, deviations):
    # Reduce each person's review channels to one profile per weighting.
    # Distinguish repeated attention from attention on liked vs disliked items.
    profiles = {}
    for name, sparse in signals.items():
        matrix = sparse[h]
        profiles[name] = np.asarray(matrix.mean(axis=0)).ravel()
        if name == "attention":
            profiles["rated"] = deviations[:, 0] @ matrix / N_HISTORY
            profiles["tasted"] = deviations[:, -1] @ matrix / N_HISTORY
    vectors = np.stack(list(profiles.values())).astype(np.float32)
    out = {}
    for channel, matrix in [("direct", prevalence[t] @ vectors.T),
                            ("shared", axes[t] @ (latent_words @ vectors.T))]:
        for key, column in zip(profiles, matrix.T):
            out[key + "_" + channel] = column
    return out


def build_features(panel):
    """Compute forecasts' inputs without accessing any target rating or prose."""
    items, means, counts, collab, embedding, axes, vec, words, scale, context = prepare_evidence(panel.ref)
    history = panel.history
    target = panel.target[["person", "item", "kind", "brewery"]]
    signals = [text_signals(rows, vec, scale, context) for rows in (history, panel.swap)]
    latent_words = axes.T @ words
    source = items.get_indexer(history["item"])
    future = items.get_indexer(target["item"])
    user_scores = history[["overall", *ASPECTS]].to_numpy() / 2
    deviations = user_scores - means[source]
    base = []
    texts = [[], []]
    for p, q in target.groupby("person").indices.items():
        start = len(base) * N_HISTORY
        i = np.arange(start, start + N_HISTORY)
        assert (history.person.iloc[i] == p).all()
        s = source[i]
        t = future[q]
        delta = deviations[i]
        centered = delta - delta.mean(axis=0)
        own = user_scores[i, 0] - user_scores[i, 0].mean()
        similarity = {
            "descriptor": normalized(words[t]) @ normalized(words[s]).T,
            "factor": embedding[t] @ embedding[s].T,
            "overlap": (collab[t] @ collab[s].T).toarray(),
            "brewery": np.equal.outer(target.brewery.to_numpy()[q], history.brewery.to_numpy()[i]).astype(float),
        }
        x = {"log_support": np.log(counts[t]), "consensus": means[t, 0],
             "severity_x_consensus": delta[:, 0].mean() * (means[t, 0] - 3.7)}
        for j, aspect in enumerate(ASPECTS, 1):
            x[aspect] = means[t, j]
            x["relative_" + aspect] = (means[t, j] - means[t, 0]) * (delta[:, j] - delta[:, 0]).mean()
        for method, kernel in similarity.items():
            x[method + "_affinity"] = kernel.mean(axis=1)
            x[method + "_rating"] = kernel @ own
            x[method + "_error"] = kernel @ centered[:, 0]
            x[method + "_aspects"] = kernel @ centered[:, 1:].mean(axis=1)
        base.append(pd.DataFrame(x))
        for store, values in zip(texts, signals):
            store.append(pd.DataFrame(transfer(values, i, t, axes, latent_words, words, centered)))
    coverage = {}
    for key, matrix in signals[0].items():
        present = matrix.getnnz(axis=1) > 0
        coverage[key] = float(np.mean(present))
    return pd.concat(base, ignore_index=True), [pd.concat(x, ignore_index=True) for x in texts], coverage
