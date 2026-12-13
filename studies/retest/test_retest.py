"""Data-integrity and information-flow tests. No synthetic outcomes are scored."""
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from .experiment import predict
from .models import BUDGETS, empirical, fixed_subsets
from .panel import load


class RetestChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        limiter = threadpool_limits(1)
        cls.addClassCleanup(limiter.restore_original_limits)
        cls.panel = load()

    def test_panel(self):
        x, k, h, small, _, fk, fh, n, dates, future = self.panel
        self.assertFalse(set(x.index[:n]).intersection(x.index[n:]))
        self.assertLess(dates[1], future[0])
        self.assertEqual(k[n:, small].shape, (150, 9))
        self.assertEqual(fk[:, ~small].shape, (150, 18))
        self.assertEqual(fh.shape, h[n:].shape)
        self.assertEqual(np.isfinite(fh).sum(), 1486)
        self.assertEqual(len(x.columns), 593)

    def test_no_lookahead_and_exact_subsets(self):
        _, k, _, sm, _, _, _, n, *_ = self.panel
        ref, y, x = k[:n, sm], k[:n, ~sm], k[n:, sm]
        model = empirical(ref, y, .15)
        out, path = model.ask(x)
        np.testing.assert_array_equal(np.sort(path, axis=1), np.tile(np.arange(9), (len(x), 1)))
        for b in BUDGETS:
            alt = 1-x
            np.put_along_axis(alt, path[:, :b], np.take_along_axis(x, path[:, :b], 1), 1)
            check, query = model.ask(alt)
            np.testing.assert_allclose(out[b], check[b])
            np.testing.assert_array_equal(query[:, :b+1], path[:, :b+1])
        bank, selected, orders = fixed_subsets(ref, y, x, .15)
        for b in BUDGETS:
            full = list(orders[b]) + sorted(set(range(9)) - set(orders[b]))
            np.testing.assert_allclose(model.ask(x, full)[0][b], selected[b])
        np.testing.assert_allclose(out[9], bank[9][0])

    def test_prior_target_answers_do_not_enter_prediction(self):
        x, k, h, sm, rate, _, _, n, *_ = self.panel
        original, _, policies, _ = predict(x, k, h, sm, rate, n)
        altered = k.copy()
        altered[n:, ~sm] = 1 - altered[n:, ~sm]
        checked, _, other, _ = predict(x, altered, h, sm, rate, n)
        for key, p in original['patience'].items():
            np.testing.assert_array_equal(p, checked['patience'][key])
        for policy, by_budget in policies.items():
            for budget, predicted in by_budget.items():
                np.testing.assert_array_equal(predicted, other[policy][budget])
        # Safety's cross-task predictor is intentionally allowed to observe Kirby.
        np.testing.assert_array_equal(original['safety']['survey'], checked['safety']['survey'])


if __name__ == '__main__':
    with threadpool_limits(1):
        unittest.main()
