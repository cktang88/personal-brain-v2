"""Synthetic fixtures only. Discovery needs neither a dataset nor network access."""

import unittest

import numpy as np
import pandas as pd

from .data import CUT, SPLIT, episodes, library
from .experiment import donors, features, person, summary
from .model import Catalogue
from .retrieval import Neighbors


def fixture():
    r, t, starts = [], [], {}
    for user, start in enumerate([CUT - 1, CUT, SPLIT - 100, SPLIT]):
        starts[user] = start
        for i in range(12):
            r.append((user, i, i % 5, start + i))
            t.append((user, i, f"w{i}", start + i + 1))
        t.extend([(user, 0, "late", start + 2), (user, 12, "known", start + 12)])
        for i in range(12, 30):
            r.append((user, i, i % 5, start + 12 + 86400 + i - 13))
            t.append((user, i, "after", start + 12 + 86400 + i))
    r = pd.DataFrame(r, columns=["userId", "movieId", "rating", "timestamp"])
    t = pd.DataFrame(t, columns=["userId", "movieId", "tag", "timestamp"])
    return r, t, pd.Series(starts), pd.RangeIndex(30)


class TestTags(unittest.TestCase):
    def test_chronology(self):
        dev, test = episodes(*fixture())
        self.assertEqual([h.who for h in dev], [1])
        self.assertEqual([h.who for h in test], [3])
        for h in dev + test:
            self.assertEqual(h.tags, [[f"w{i}"] for i in range(12)])
            np.testing.assert_array_equal(h.target, np.arange(14, 30))
            self.assertTrue((h.future > h.stamp + 86400).all())

    def test_reject_duplicate_ratings(self):
        r, t, begins, ids = fixture()
        with self.assertRaises(ValueError):
            episodes(pd.concat([r, r]), t, begins, ids)

    def test_library_time_boundary(self):
        r = pd.DataFrame({"movieId": np.repeat([0, 1], 100), "timestamp": [CUT - 1] * 199 + [CUT]})
        self.assertEqual(library(r).tolist(), [0])

    def test_estimators_ignore_future_answers_and_hidden_support(self):
        r, t, starts, ids = fixture()
        dev, test = episodes(r, t, starts, ids)
        h = test[0]
        m = pd.DataFrame({"genres": ["g"] * len(ids), "title": ["x (1999)"] * len(ids)}, index=ids)
        ref = {
            "cf": np.eye(len(ids)),
            "quality": np.ones(len(ids)),
            "spread": np.ones(len(ids)),
            "count": np.full(len(ids), 110),
        }
        t.loc[t.userId == 0, "timestamp"] -= 20
        cat = Catalogue(t[t.timestamp < CUT], m, ref)
        pool = Neighbors(t, m, ref, r)
        self.assertEqual(pool.users.tolist(), [0])
        self.assertNotIn("after", pool.words)
        first = features(cat, h, 3)
        a = pool.blocks(cat, h)
        rotated = pool.blocks(cat, h, rotate=True)
        np.testing.assert_allclose(a[0], rotated[0])
        np.testing.assert_allclose(a[1][:, :2], rotated[1][:, :2])
        h.labels[:] = 999
        h.future[:] = 999
        for old, new in zip(a, pool.blocks(cat, h)):
            np.testing.assert_array_equal(old, new)
        h.tags[3:] = [["invisible"]] * 9
        h.scores[3:] = 999
        h.support[3:] = 999
        last = features(cat, h, 3)
        for key in first[2]:
            np.testing.assert_array_equal(first[2][key], last[2][key])
        self.assertEqual(donors(cat, dev, test, 3).tolist(), [0])

    def test_bootstrap_pairs_viewers_and_skips_ties(self):
        rows = []
        for y in (np.arange(3.0), np.zeros(5)):
            scores = {"population": -y, "signed": y, "ratings": -y}
            rows.append(person(y, scores, np.ones(len(y), bool)))
        result = summary(rows, controls=("ratings",))
        self.assertEqual(result["order"]["people"], 1)
        self.assertEqual(result["order"]["signed_gain"]["ratings"], [1.0] * 3)
        self.assertEqual(result["contrast"]["people"], 2)
        self.assertAlmostEqual(result["contrast"]["signed_gain"]["ratings"][0], 2.0)

    def test_within_person_loss(self):
        y = np.arange(4.0)
        pred = y**2
        result = person(y, {"population": -y, "model": pred}, np.ones(4, bool))["model"]
        i, j = np.triu_indices(4, 1)
        err = y - pred
        self.assertAlmostEqual(result["contrast"], np.mean((err[i] - err[j]) ** 2) / 2)
        self.assertEqual(result["reversal"], 1.0)
