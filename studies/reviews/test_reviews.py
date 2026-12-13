"""Synthetic checks. Nothing in this module loads the source corpus."""
import unittest

import numpy as np
import pandas as pd

from .cohort import ASPECTS, cohort
from .evaluate import by_person, center, forecasts, pair_scores
from .features import directed


class Reviews(unittest.TestCase):
    def test_prospective_matching(self):
        cutoff = int(pd.Timestamp("2011-01-01", tz="UTC").timestamp())
        rows = []

        def add(person, bucket, day, item, rating=8, aspect=8):
            kind = int(item >= 16 and item != 22)
            rows.append([person, bucket, cutoff + day * 86400, item, kind, rating, *[aspect]*4])

        for i in range(24):
            for p in range(9 if i == 23 else 10):
                add(p, 10, -20, i)
            add(10, 12, 1, i)
            add(30, 85, -1 if i < 16 else 0, i)
            add(31, 65, -1 if i < 16 else 0, i)
            if i < 16:
                add(11, 40, -5, i)
                add(12, 41, -4, i)
                add(13, 41, -3, i, aspect=9)
                add(14, 41, -2, i, rating=7)
                add(15, 41, 0, i)
        data = pd.DataFrame(rows, columns=["person", "bucket", "time", "item", "kind",
                                           "overall", *ASPECTS]).sort_values("time")
        panel = cohort(data, 2011)
        self.assertTrue((panel.ref.time < cutoff).all())
        self.assertEqual(set(panel.target.person), {30})
        self.assertEqual(set(panel.target["item"]), set(range(16, 22)))
        self.assertEqual(panel.swap.person.tolist(), [12]*16)
        np.testing.assert_array_equal(panel.history["item"], panel.swap["item"])
        data.loc[data.time >= cutoff, "overall"] = 2
        altered = cohort(data, 2011)
        for key in ("ref", "history", "swap"):
            pd.testing.assert_frame_equal(getattr(panel, key), getattr(altered, key))
        np.testing.assert_array_equal(panel.target.index, altered.target.index)

    def test_no_test_labels_needed_for_prediction(self):
        rng = np.random.default_rng(1)
        train = dict(base=rng.normal(size=(10, 3)), real=rng.normal(size=(10, 12)),
                     swap=rng.normal(size=(10, 12)), counts=np.array([4, 6]),
                     labels=rng.normal(size=10), consensus=np.zeros(10))
        test = {key: train[key].copy() for key in ("base", "real", "swap", "consensus")}
        first = forecasts(train, test)
        test["real"][:, 3:6] += 1
        second = forecasts(train, test)
        for name in ("numeric", "unordered", "matched_swap", "refit_swap"):
            np.testing.assert_array_equal(first[name], second[name])
        self.assertFalse(np.allclose(first["full"], second["full"]))

    def test_person_weighting_and_pairs(self):
        n = np.array([2, 3])
        y = np.array([3., 5., 2., 2., 2.])
        c = np.array([3., 3.1, 2., 2., 2.])
        np.testing.assert_array_equal(by_person(center(y, n)**2, n), [1., 0.])
        accuracy, count = pair_scores(y, c, np.zeros((5, 1)), n)
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(accuracy, [[1.]])
        accuracy, _ = pair_scores(y, np.zeros(5), np.zeros((5, 1)), n)
        np.testing.assert_array_equal(accuracy, [[.5]])

    def test_direction_and_negation(self):
        quantity, opinion, _ = directed(["too sweet", "not too sweet", "love sweet", "never love sweet"],
                                        {"sweet": 0}, [0])
        np.testing.assert_array_equal(quantity.toarray().ravel(), [-1, 0, 0, 0])
        np.testing.assert_array_equal(opinion.toarray().ravel(), [0, 0, 1, -1])
