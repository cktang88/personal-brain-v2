"""Sanity checks against observed Twin responses and independent formulas."""
import unittest

import numpy as np
from scipy.stats import rankdata

from .generalizability import anova, decision, double_center, outcomes, profiles, ratings


class ReliabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y = ratings()

    def test_orthogonality(self):
        df, ms, _ = anova(self.y)
        self.assertEqual(sum(df.values()), self.y.size - 1)
        self.assertAlmostEqual(sum(df[k]*ms[k] for k in df), self.y.size*self.y.var())
        with self.assertRaises(ValueError):
            anova(self.y[:, :, :1])

    def test_interaction_retest_identity(self):
        _, _, v = anova(self.y)
        r = profiles(self.y)
        self.assertAlmostEqual(v["pi"] / (v["pi"] + v["pio"]), r["single_profile_G"])
        z = double_center(rankdata(self.y, axis=1))
        rho = np.corrcoef(z[:, :, 0].ravel(), z[:, :, 1].ravel())[0, 1]
        self.assertAlmostEqual(rho, r["ordinal_profile_r"])

    def test_decision_and_counts(self):
        _, _, v = anova(self.y)
        metrics = decision(v, 10, 1)
        self.assertLessEqual(metrics["absolute_phi"], metrics["relative_G"])
        counts = outcomes(self.y)
        np.testing.assert_array_equal(counts["opposite_strict"] + counts["same_strict"]
                                      + counts["any_tie"], np.full(len(self.y), 45))
        self.assertEqual(counts["same_strict"].sum(), 8860)
        self.assertEqual(counts["opposite_strict"].sum(), 1086)
        np.testing.assert_array_equal(counts["tied_once"] + counts["tied_twice"], counts["any_tie"])
