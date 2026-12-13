"""Structural tests only. Generated fixtures are never used as human evidence."""
import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from . import experiment as e
from . import source


class GridTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.data = self.rng.uniform(-5, 5, (100, 24))
        self.sim = self.rng.uniform(0, 1, (50, 50))

    def test_no_overlap(self):
        self.assertEqual(sorted(e.ANCHORS+e.PEOPLE+e.PARTIES+e.COALITIONS), list(range(24)))
        self.assertTrue(set(e.MEMBERS.flatten()).issubset(set(e.PARTIES)))

    def test_pole_reversal(self):
        x = self.data + 5
        y = x.copy()
        y[::3] = 10 - y[::3]
        assert_allclose(e.align(x), e.align(y))
        y[0, e.ANCHORS] = 5
        with self.assertRaises(ValueError):
            e.align(y)
        labels = [("one", "two"), ("two", "one")]
        past, future = e.text_kernels(labels, labels)
        assert_allclose(past, 1)
        assert_allclose(future, 1)

    def test_anchorless_equivariance(self):
        a = self.data[:50, :8]
        b = self.data[:50, 8:]
        q = self.data[50:, :8]
        def predict(q):
            return e.probe(a, b, q, self.sim, 4, list(range(8)), 1., 1.)
        for model in ("ridge_without_new_anchors", "signed_profile_fit"):
            assert_allclose(predict(-q)[model], -predict(q)[model], atol=1e-12)

    def test_only_chosen_landmarks_matter(self):
        a = self.data[:50, :10]
        b = self.data[:50, 10:]
        q = self.data[50:, :10]
        order = e.schedule(a, b, 4.)
        self.assertEqual(sorted(order), list(range(10)))
        def predict():
            return e.probe(a, b, q, self.sim, 4, order, 4., 4.)
        old = predict()
        q[:, order[4:]] = np.nan
        for name, pred in predict().items():
            assert_allclose(old[name], pred)

    def test_no_historical_coalition_dependence(self):
        def run():
            return e.family(self.data, np.eye(50), self.sim, e.PEOPLE, e.COALITIONS, True)
        with patch.object(e, "DRAWS", 2):
            old = run()
            self.data[:50, e.COALITIONS] = np.nan
            self.assertEqual(old, run())

    def test_no_future_target_dependence(self):
        # Intercept predictions before scoring, including those using text.
        def capture():
            with patch.object(e, "score", side_effect=lambda p, y, m: p.tolist()):
                return e.family(self.data, np.eye(50), self.sim, e.PEOPLE, e.PARTIES)["budgets"]
        with patch.object(e, "DRAWS", 2):
            old = capture()
            self.data[50:, e.PARTIES] *= -1
            self.assertEqual(old, capture())

    def test_purged_subset(self):
        for i in range(50):
            mask = e.purge_mask(self.sim, i).reshape(5, 10)
            self.assertFalse(mask[:, i%10].any())
            assert_allclose(mask.sum(axis=1), 7)
            for keep, row in zip(mask, self.sim[i].reshape(5, 10)):
                removed = ~keep
                removed[i%10] = False
                self.assertGreaterEqual(row[removed].min(), row[keep].max())

    def test_corrupted_cache_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory() as name:
            cache = Path(name)
            (cache / min(source.HASHES)).write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                source.load(cache)


if __name__ == "__main__":
    unittest.main()
