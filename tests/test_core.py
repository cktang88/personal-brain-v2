"""Regression checks using actual survey rows from the experiment cache."""
import unittest
from dataclasses import replace

import numpy as np

from brain.contrast import Contrast
from brain.data import load
from brain.design import probes
from brain.evaluate import method, selected
from brain.model import fit
from brain.select import BUDGETS, configuration
from brain.session import Brain
from studies.changes.economy import columns, read
from studies.changes.programs import programs


class SurveyTests(unittest.TestCase):
    def test_fit_cannot_depend_on_withheld_outcomes(self):
        for name in ("twin", "taste"):
            panel = load(name)
            source, target = panel.columns("source"), panel.columns("test")
            test = panel.people("test")
            self.assertFalse(np.intersect1d(source, target).size)
            self.assertFalse(np.intersect1d(panel.people("fit"), test).size)
            history = panel.answers[np.ix_(test, source)]
            for known in (False, True):
                with self.subTest(name=name, known=known):
                    erased = panel.answers.copy()
                    erased[test] = np.nan
                    if not known:
                        erased[:, target] = np.nan
                    cfg = configuration(name, known)
                    normal = selected(fit(panel, target, known), cfg)
                    masked = selected(fit(replace(panel, answers=erased), target, known), cfg)
                    order = probes(normal, cfg["design"], max(BUDGETS))
                    np.testing.assert_array_equal(order, probes(masked, cfg["design"], max(BUDGETS)))
                    for k in BUDGETS:
                        j = order[:k]
                        args = j, history[:, j], method(cfg, k)
                        np.testing.assert_allclose(normal.predict(*args), masked.predict(*args))

    def test_session_matches_batch_prediction_after_each_update(self):
        for name in ("twin", "taste"):
            session = Brain(name)
            panel = session.panel
            target = panel.columns("test")
            task = selected(fit(panel, target, False), session.cfg)
            history = panel.answers[np.ix_(panel.people("test"), panel.columns("source"))]
            person = history[np.flatnonzero(np.isfinite(history).all(axis=1))[0]]
            observed = []
            for k in range(9):
                with self.subTest(name=name, count=k):
                    if k:
                        item, text = session.next_question()
                        self.assertNotIn(item, session.answers)
                        self.assertEqual(text, panel.items.loc[item, "text"])
                        observed.append(session.source.index.get_loc(item))
                        session.observe(item, person[observed[-1]])
                    expected = task.predict(observed, person[None, observed], method(session.cfg, k))
                    actual = session.predict()
                    self.assertTrue(actual.index.equals(panel.items.index[target]))
                    np.testing.assert_allclose(actual, expected[0], atol=1e-10)
            # A new identifier for an identical description should need no labels.
            questions = panel.semantics().iloc[target].copy()
            questions.index = ["unseen_" + key for key in questions.index]
            np.testing.assert_allclose(session.predict(questions), expected[0], atol=1e-10)
            with self.assertRaises(ValueError):
                session.predict(panel.semantics().loc[[session.source.index[0]]])

    def test_no_answer_returns_prior_even_for_neighbor_models(self):
        panel = load("twin")
        task = fit(panel, panel.columns("test"), True)
        for model in ("knn:40", "style", "joint:0.1"):
            prediction = task.predict([0, 1], [[np.nan, np.nan]], model)
            np.testing.assert_allclose(prediction[0], task.base)


class ChangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Run the arithmetic checks on a small subset of real reference people.
        people = load("twin").people("fit")[:48]
        cls.time = read("time", [0, 1], people)
        cls.risk = read("risk", [0, 1], people)

    def test_signed_effects_and_schedule_alignment(self):
        for domain, history in (("time", self.time), ("risk", self.risk)):
            small, probes8 = np.split(history, 2, axis=1)
            first, second = np.split(small, 2, axis=1)
            delta = np.c_[-np.eye(first.shape[1]), np.eye(first.shape[1])]
            effects = small @ delta.T
            np.testing.assert_array_equal(effects, second - first)
            self.assertEqual(set(np.unique(effects)), {-1., 0., 1.})
            model = Contrast(probes8[:32, :6], effects[:32])
            pred, path, weights = model.replay(probes8[32:, :6])
            np.testing.assert_allclose(pred, (weights @ small[:32]) @ delta.T, atol=1e-12)
            masked = np.full((len(path), 6), np.nan)
            rows = np.arange(len(path))[:, None]
            masked[rows, path] = probes8[32:][rows, path]
            replay, ids, _ = model.replay(masked)
            np.testing.assert_array_equal(ids, path)
            np.testing.assert_allclose(replay, pred)
            for i, js in enumerate(path):
                answers = {}
                for j in js:
                    self.assertEqual(model.next_probe(answers), j)
                    answers[j] = masked[i, j]
                np.testing.assert_allclose(model.predict(answers), pred[i], atol=1e-12)
            self.assertFalse(set(columns(domain, 2)) & set(columns(domain, 0) + columns(domain, 1)))
        # The same $3 premium has a different row ID on each time schedule.
        self.assertEqual([columns("time", k)[0] for k in range(3)],
                         ["QID84_4", "QID244_5", "QID245_6"])

    def test_leave_one_out_removes_person_from_leaf_and_global_prior(self):
        small, larger = np.split(self.risk, 2, axis=1)
        gains, losses = np.split(small, 2, axis=1)
        model = Contrast(larger[:, [1, 6, 12, 16, 23]], losses - gains, shrink=3.5)
        for cols, estimated in model.cost.items():
            direct = np.zeros_like(estimated)
            for i, row in enumerate(model.x):
                remaining = np.arange(model.n) != i
                others = model.effects[remaining]
                matches = (model.x[remaining][:, cols] == row[list(cols)]).all(axis=1)
                forecast = (others[matches].sum(0) + model.shrink * others.mean(0)) / (
                    matches.sum() + model.shrink)
                code = sum(row[j] << bit for bit, j in enumerate(cols))
                direct[code] += np.square(forecast - model.effects[i]).sum()
            np.testing.assert_allclose(estimated, direct, atol=1e-10)
        self.assertLessEqual(model.planning_loss, model.fixed_objective + 1e-12)

    def test_rule_interview_and_disambiguation_keep_outcomes_hidden(self):
        rules = programs("time").fit(self.time[:32])
        delta = np.c_[-np.eye(7), np.eye(7)][::2]
        available = range(14, 28)
        respondents = self.time[32:]
        pred, ids, weights = rules.replay(respondents, available, delta)
        self.assertTrue(np.all(ids >= 14))
        masked = np.full_like(respondents, np.nan)
        rows = np.arange(len(ids))[:, None]
        masked[rows, ids] = respondents[rows, ids]
        np.testing.assert_allclose(rules.replay(masked, available, delta)[0], pred)
        self.assertTrue(np.all(weights @ rules.low <= pred + 1e-12))
        self.assertTrue(np.all(weights @ rules.high >= pred - 1e-12))
        with self.assertRaises(ValueError):
            rules.replay(respondents, [14, 15, 15], delta, budget=3)
        with self.assertRaises(ValueError):
            rules.resolve({}, [0], delta)
        answers = dict(zip(ids[0], respondents[0, ids[0]]))
        allowed = np.flatnonzero(~np.any(delta, axis=0))
        j, branches = rules.resolve(answers, allowed, delta)
        self.assertIn(j, allowed)
        # Marginalizing over the unknown probe must recover the original forecast.
        rate = pred[0, j]
        np.testing.assert_allclose((1 - rate) * branches[0] + rate * branches[1], pred[0])


if __name__ == "__main__":
    unittest.main()
