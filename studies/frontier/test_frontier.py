"""Structural tests. These toy arrays test arithmetic and isolation, not efficacy."""
import unittest

import numpy as np

from .learn import HUMAN, experiment, kernel, residual_views, rps, valid
from .metrics import matched
from .panel import FIT, LEVELS, answers


class CheckFrontier(unittest.TestCase):
    def test_ranked_probability_score(self):
        low = answers(np.ones((2, 18)))
        high = answers(np.tile(LEVELS, (2, 1)))
        np.testing.assert_allclose(rps(low, high), 1)
        np.testing.assert_allclose(rps(high / 2, high), 0.25)
        np.testing.assert_allclose(rps(valid(high), high), 0)

    def test_ordinal_projection(self):
        p = valid(np.tile([1.1, 0.7, -1, 0.9, 0.8, 0.2], (2, 18, 1)))
        assert (p[..., :-1] >= p[..., 1:]).all()
        assert (p[:, :10, 4:] == 0).all()
        assert (p >= 0).all() and (p <= 1).all()

    def test_pattern_match_ignores_uniform_shift(self):
        strata = np.zeros((2, 2))
        y = np.ones((2, 18))
        y[0, 0], y[1, 1] = 4, 4
        y = answers(y)
        self.assertEqual(matched(y, y, strata)["pattern_match"], 1.0)
        self.assertEqual(matched(y[::-1], y, strata)["pattern_match"], 0.0)
        shifted = answers(np.repeat([[1], [3]], 18, axis=1))
        self.assertEqual(matched(shifted, y, strata)["pattern_match"], 0.5)

    def test_assignment_uncertainty_removes_whole_people(self):
        rng = np.random.default_rng(99)
        p = answers(rng.integers(1, 6, size=(8, 18)))
        y = answers(rng.integers(1, 6, size=(8, 18)))
        strata = np.zeros((8, 2))
        strata[4:, 0] = 1
        strata[-1, 0] = 2  # singleton
        scores = matched(p, y, strata)
        leave_one_out = []
        for k in range(8):
            keep = np.arange(8) != k
            leave_one_out.append(matched(p[keep], y[keep], strata[keep])["pattern_match"])
        self.assertAlmostEqual(scores["pattern_match_jackknife_se"],
                               np.sqrt(7) * np.std(leave_one_out))

    def test_kernel_ignores_test_distribution(self):
        rng = np.random.default_rng(32)
        views = {k: rng.normal(size=(FIT + 3, 4)) for k in ("party", "style", "traits")}
        original = residual_views(views)["traits"]
        for x in views.values():
            x[-1] *= 1e6
        perturbed = residual_views(views)["traits"]
        np.testing.assert_allclose(kernel(original)[:-1], kernel(perturbed)[:-1])

    def test_new_model_calibration_ignores_test_labels(self):
        rng = np.random.default_rng(52)
        p = answers(rng.integers(1, 6, size=(25, 18)))
        y = answers(rng.integers(1, 6, size=(25, 18)))
        views = {key: rng.normal(size=(25, 2)) for key in HUMAN}
        views["new"] = p.reshape(25, -1)
        args = dict(n_fit=10, n_dev=5, trees=False)
        actual, _, _ = experiment(views, y, {"new": p}, **args)
        y[15:] = np.nan
        without, _, _ = experiment(views, y, {"new": p}, **args)
        for key in actual:
            np.testing.assert_allclose(actual[key], without[key])


if __name__ == "__main__":
    unittest.main()
