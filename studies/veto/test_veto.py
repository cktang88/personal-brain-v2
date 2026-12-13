from pathlib import Path
import json
import unittest

import numpy as np

from studies.trolley.experiment import ROOT, load, split
from .rules import execute, Population, profiles


class TestVeto(unittest.TestCase):
    def test_precedence(self):
        clause = "Veto if harm is intended unless there is contact"
        self.assertEqual(execute(clause, 1, 1, 1), 0.)
        self.assertEqual(execute(clause, 1, 0, 1), 1.)
        self.assertEqual(execute(clause, 1, 1, 1, compensate=True), .5)
        with self.assertRaises(ValueError):
            execute(clause, 0, 1, 1)
        with self.assertRaises(ValueError):
            execute("Veto if unknown", 0, 0, 0)

    def test_programs_unique(self):
        for kind in ("veto", "tradeoff", "both"):
            values, descriptions = profiles(kind)
            self.assertEqual(len(descriptions), len(np.unique(values,axis=0)))
            if kind == "veto":
                self.assertTrue(np.isin(values, [0.,1.]).all())

    def test_posterior_permutation(self):
        p = load()
        fit, _, test = split(len(p.y))
        src = p.story != p.story[0]
        cells = p.cell[src]
        model = Population.fit("veto",cells,p.y[np.ix_(fit,src)])
        answers = p.y[np.ix_(test,src)][:,:8]
        values = model.infer(cells[:8], answers)
        np.testing.assert_allclose(values,model.infer(cells[:8][::-1],answers[:,::-1]))
        empty = model.infer(cells[:0], answers[:1,:0])
        np.testing.assert_allclose(empty[0], model.prior @ model.expectation)
        self.assertTrue(np.all((values>=1) & (values<=7)))

    def test_benchmark_matches(self):
        scores = json.loads(Path(__file__).with_name("results.json").read_text())
        reference = json.loads((ROOT/"results.json").read_text())
        for regime, old in [("random","story_holdout"),
                            ("exclude_target_cells","story_and_person_cell_holdout")]:
            for method in ("mixture","direct","disjoint"):
                new = scores[regime]["scores"][method]
                for metric, expected in reference[old]["8"]["scores"][method].items():
                    self.assertAlmostEqual(new[metric],expected,places=10)
