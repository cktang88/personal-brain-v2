"""Information barriers and algebraic checks on the real panel."""
import json
import unittest

import numpy as np
from scipy.spatial.distance import cdist

from brain.data import ROOT
from studies.field.challenge import kernel, pooled, predict, rules, study
from studies.field.score import proxy


class FieldChallengeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.op, cls.train, cls.test, cls.names = proxy()

    def test_reproduces_original_anchors_and_ignores_target(self):
        original = json.loads((ROOT/"studies/field/proxy.json").read_text())
        x = self.x.copy()
        # The unseen object's historical answers for everyone and its late
        # answers for all training people must be irrelevant to that fold.
        x[:, 3, 0] = 8-x[:, 3, 0]
        x[self.train, 3, 1] = 8-x[self.train, 3, 1]
        result = study(x, self.op, self.train, self.test, self.names)
        fold = self.names[3]
        expected = json.loads((ROOT/"studies/field/challenge.json").read_text())
        for key, value in result["domains"][fold].items():
            self.assertAlmostEqual(value, expected["domains"][fold][key], places=7)
            if key in ("field", "raw_points", "no_person"):
                self.assertAlmostEqual(value, original["domains"][fold][key], places=9)

    def test_exact_compression_and_categorical_predictions(self):
        bank = self.x[self.train[:80], :3]
        history = self.x[self.test[:30], :3, 0]
        x, y, q = pooled(bank, history, lambda a: a.mean(1))
        gram = lambda z: np.exp(-cdist(z, x, "sqeuclidean")/2)
        direct = gram(q) @ np.linalg.solve(gram(x)+.03*len(x)*np.eye(len(x)), y)
        np.testing.assert_allclose(kernel(x, y, q), direct, atol=1e-9)
        _, pmf, _ = predict(bank, history)
        for values in pmf.values():
            np.testing.assert_allclose(values.sum(1), 1)
            self.assertTrue((values >= 0).all())

    def test_exception_rule_on_observed_answers(self):
        raw = self.x[self.train, :3, 0]
        b, r = raw[:, :, 0], raw[:, :, 1]
        v = rules(raw)
        np.testing.assert_array_equal(v[:, 1], ((r >= 6) & (b < 6)).any(1))
        self.assertTrue(((v[:, 0] == 1) & (v[:, 1] == 0)).any())
        self.assertTrue(((v[:, 0] == 1) & (v[:, 1] == 1)).any())


if __name__ == "__main__":
    unittest.main()
