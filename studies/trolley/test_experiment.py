"""Protocol and numerical checks, using only the human panel's development split."""

import unittest

import numpy as np

from . import experiment as e


class StudyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (e.ROOT / ".cache" / "Trolley.csv").exists():
            raise unittest.SkipTest("Run the validation stage to fetch the checked Trolley panel")
        cls.p = e.load()
        cls.train, cls.dev, cls.test = e.split(len(cls.p.y))
        cls.src = np.flatnonzero(cls.p.story != "bur")
        cls.tgt = np.flatnonzero(cls.p.story == "bur")
        cls.fold = e.Fold(cls.p.y[np.ix_(cls.train, cls.src)],
                          cls.p.cell[cls.src], cls.p.story[cls.src], cls.p.cell[cls.tgt])
        cls.obs = cls.p.y[np.ix_(cls.dev, cls.src)]

    def test_protocol(self):
        np.testing.assert_array_equal(np.sort(np.r_[self.train, self.dev, self.test]),
                                      np.arange(331))
        for s in np.unique(self.p.story):
            cells = self.p.cell[self.p.story == s]
            eligible = np.flatnonzero(~np.isin(self.p.cell, cells))
            self.assertGreaterEqual(len(eligible), 8)
            self.assertFalse(np.any(self.p.story[eligible] == s))
            self.assertGreaterEqual(np.bincount(self.p.cell[self.p.story != s]).min(), 2)

    def test_full_profile_permutation(self):
        ix = e.matched_permutation(self.obs[:, :8])
        np.testing.assert_array_equal(np.sort(ix), np.arange(len(self.dev)))
        self.assertFalse(np.any(ix == np.arange(len(ix))))

    def test_sequential_information_and_individual_independence(self):
        allowed = np.arange(16)
        calls = []
        rows = np.arange(len(self.dev))

        def reveal(idx):
            self.assertTrue(np.all(np.isin(idx, allowed)))
            calls.append(idx)
            return self.obs[rows, idx]

        queries, ratings = self.fold.adaptive(allowed, len(rows), 8, reveal)
        np.testing.assert_array_equal(queries, np.column_stack(calls))
        np.testing.assert_array_equal(ratings, self.obs[rows[:, None], queries])
        self.assertTrue(all(len(np.unique(row)) == 8 for row in queries))
        self.assertEqual(len(np.unique(queries[:, 0])), 1)
        self.assertGreater(len(np.unique(queries, axis=0)), 1)
        # Change every unobserved answer. Each observed prefix must be unchanged.
        censored = np.full_like(self.obs, np.nan)
        censored[rows[:, None], queries] = ratings
        repeated, _ = self.fold.adaptive(allowed, len(rows), 8, lambda idx: censored[rows, idx])
        np.testing.assert_array_equal(queries, repeated)
        batched = self.fold.predict_adaptive(queries, ratings, 2.)
        for i in (0, 1, 20):
            q, a = self.fold.adaptive(allowed, 1, 8, lambda idx: self.obs[i, idx])
            np.testing.assert_array_equal(q[0], queries[i])
            np.testing.assert_allclose(batched[i], self.fold.mixture(q[0], a, 2., False)[0])

    def test_style_cannot_reverse_and_predictions_in_range(self):
        idx = np.arange(8)
        for name in e.LEARNED:
            pred = self.fold.predict(name, idx, self.obs[:, idx], 2.)
            self.assertTrue(np.all((pred >= 1) & (pred <= 7)))
            if name in ("style", "mixture_style"):
                diff = self.fold.contrasts.T
                self.assertTrue(np.all((pred @ diff) * (self.fold.base @ diff) >= -1e-10))

    def test_no_population_ridge_matches_primal(self):
        x = self.p.features[self.src[:8]]
        target = self.p.features[self.tgt]
        observed = self.obs[:, :8]
        coef = np.linalg.solve(x.T @ x + 1.4**2*np.eye(x.shape[1]), x.T @ (observed-4).T)
        np.testing.assert_allclose(e.personal_ridge(x, observed, target),
                                   np.clip(4 + (target @ coef).T, 1., 7.))


if __name__ == "__main__":
    unittest.main()
