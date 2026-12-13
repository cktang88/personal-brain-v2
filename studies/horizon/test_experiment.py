"""Check prospective masking and posterior calculations on real observations."""

import unittest

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from . import experiment as e


class HorizonChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (e.HERE / ".cache" / "choice.csv").exists():
            raise unittest.SkipTest("Run validation first to fetch the Horizon observations")
        cls.panel = e.load()
        cls.reference = cls.panel.subset(slice(31, 60))
        cls.dev = cls.reference.subset(slice(0, 5))
        cls.prior = e.Prior(cls.reference.subset(slice(5, 29)), "flexible", 10.)

    def test_no_free_trial_features(self):
        data = pd.read_csv(e.fetch(), usecols=[
            "participant", "task", "trial", "forced_choice", "choice", "reward", "horizon"])
        data.loc[data.trial >= 4, "reward"] = np.nan
        data.loc[data.trial >= 4, "choice"] = 1-data.loc[data.trial >= 4, "choice"]
        other = e.design(data)
        for key in vars(self.panel):
            if key != "choice":
                np.testing.assert_array_equal(getattr(self.panel, key), getattr(other, key))
        np.testing.assert_array_equal(other.choice, 1-self.panel.choice)

    def test_order_horizon_and_duplicates(self):
        np.testing.assert_array_equal(self.panel.first.sum(axis=1),
                                      np.repeat([320, 160], [31, 29]))
        rows = np.arange(60)[:, None]
        for scenario in e.SCENARIOS:
            source, target = scenario.split("_to_")
            ix, mask = e.history(self.panel, scenario, 2, 17)
            self.assertTrue((ix < 160).all())
            self.assertTrue(self.panel.first[rows, ix].all())
            self.assertFalse(mask[:, :160].any())
            self.assertTrue(self.panel.first[mask].all())
            if source != "mixed":
                self.assertTrue((self.panel.horizon[rows, ix] == (source == "long")).all())
            self.assertTrue((self.panel.horizon[mask] == (target == "long")).all())
            self.assertTrue((np.diff(np.sort(ix, axis=-1), axis=-1) > 0).all())

    def test_unseen_labels_and_swaps(self):
        ids = np.arange(5)
        ix, _ = e.history(self.dev, "short_to_long", 2, 99)
        off = self.prior.logits(self.dev)
        censored = self.dev.subset(ids)
        censored.choice = np.full_like(censored.choice, np.nan, dtype=float)
        censored.choice[ids[:, None], ix] = self.dev.choice[ids[:, None], ix]
        for method in (*e.PERSONAL, "scratch"):
            f = e.personalize(self.prior, self.dev, off, ix, method, 1.)
            g = e.personalize(self.prior, censored, off, ix, method, 1.)
            self.assertTrue(np.all(np.isfinite(g(ids))))
            np.testing.assert_allclose(f(ids), g(ids))
            swaps = np.stack([np.roll(ids, i) for i in [1, 2]])
            for r in range(2):
                np.testing.assert_allclose(f(swaps)[r], f(swaps[r])[r])
                self.assertFalse((swaps[r] == ids).any())

    def test_likelihood_solver_against_scipy(self):
        x, y = self.dev.shared[0, :48], self.dev.choice[0, :48]
        coef, _ = e.logistic(x, y, 0., np.eye(4))
        def objective(w):
            z = x @ w
            return np.logaddexp(0, z).sum() - y@z + w@w/2, x.T @ (expit(z)-y) + w
        scipy_fit = minimize(objective, np.zeros(4), jac=True, method="BFGS")
        np.testing.assert_allclose(coef, scipy_fit.x, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
