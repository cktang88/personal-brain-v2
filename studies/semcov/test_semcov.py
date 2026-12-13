"""Algebra checks for the covariance learner (synthetic inputs test code, not claims)."""
import unittest

import numpy as np

from brain import relate


class CovarianceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        load = rng.normal(size=(6, 2))
        self.r_ss = load @ load.T + np.eye(6)
        d = np.sqrt(np.diag(self.r_ss))
        self.r_ss /= np.outer(d, d)
        self.r_st = rng.uniform(-.3, .3, size=(6, 3))
        self.cov = relate.Covariance(np.full(6, 3.), np.ones(6), self.r_ss, self.r_st,
                                     np.array([3., 3.5, 2.5]), np.ones(3), noise=.2)

    def test_matches_gaussian_conditioning(self):
        asked, a = np.array([4, 1]), np.array([[4., 2.]])
        k = self.r_ss[np.ix_(asked, asked)] + .2 * np.eye(2)
        expected = self.cov.prior_t + (a - 3) @ np.linalg.solve(k, self.r_st[asked])
        np.testing.assert_allclose(self.cov.predict(asked, a), np.clip(expected, 1, 5))

    def test_skips_are_ignored_and_no_answers_give_prior(self):
        both = self.cov.predict([4, 1], [[4., np.nan]])
        one = self.cov.predict([4], [[4.]])
        np.testing.assert_allclose(both, one)
        np.testing.assert_allclose(self.cov.predict([4], [[np.nan]])[0], self.cov.prior_t)

    def test_plan_starts_with_most_informative_question(self):
        gain = (self.r_st ** 2).sum(1) / (1 + .2)
        self.assertEqual(self.cov.plan(1)[0], int(gain.argmax()))
        self.assertEqual(len(set(self.cov.plan(6))), 6)

    def test_link_parser(self):
        out = relate.parse_links('{"s1": 0.2, "s3": -1.5, s2: .05}', 4)
        np.testing.assert_allclose(out[:3], [.2, .05, -.95])
        self.assertTrue(np.isnan(out[3]))


if __name__ == "__main__":
    unittest.main()
