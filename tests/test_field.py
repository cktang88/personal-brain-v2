"""Algebra, information boundaries and persistence. No generated user outcomes."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from brain.data import ROOT, load
from brain.field import Field
from brain.neural import Portable
from studies.field.collect import OPERATORS, schedule
from studies.field.score import proxy, study


class PersonalStateTests(unittest.TestCase):
    def test_pilot_balanced_and_component_identified(self):
        for bank, size in [("function", 40), ("stimuli", 48)]:
            items, groups = schedule(bank, "a")
            self.assertEqual(len(items),size)
            self.assertEqual(len(set(items.values())),size)
            self.assertEqual(sorted(sum(groups, [])),sorted(items))
            self.assertTrue(all(r==i for i,group in enumerate(groups) for d,r,k in group))
            self.assertTrue(all(len({k[0] for k in g[i:i+4]})==4 for g in groups
                                for i in range(len(g)-3)))
            self.assertTrue((OPERATORS[bank].sum(1)==0).all())
        op = OPERATORS["function"]
        # Columns are intercept, complexity, efficacy, interaction, dependence.
        design = np.array([[1,0,0,0,0],[1,0,1,0,0],[1,1,0,0,0],[1,1,1,1,0],[1,1,1,1,1]])
        np.testing.assert_array_equal((op @ design)[:,1:],np.eye(4))

    def test_field_source_only_and_export(self):
        x, op, train, test, names = proxy()
        f = Field.fit(x[train,:3]@op.T)
        d = (x[test[0],:3]@op.T)
        past = [(j,0,0,d[j,0,0]) for j in (0,1)]
        gain,key = f.next_probe(past,[(j,0,0) for j in (0,1,2)])
        self.assertEqual(key,(2,0,0))
        self.assertGreaterEqual(gain,-1e-10)
        a = json.loads(json.dumps(f.export(past,["risk-minus-benefit"])))
        self.assertLessEqual(a["posterior_covariance"][0][0],f.shared[0,0]+1e-9)
        np.testing.assert_allclose(f.condition(past)[0], f.condition(past[::-1])[0])
        with self.assertRaises(ValueError):
            f.condition(past+past)
        # Mutating held-domain source ratings cannot move estimates of that domain.
        original = study(x,op,train,test,names)
        x[train,3] = 8-x[train,3]
        new = study(x,op,train,test,names)
        self.assertEqual(original["domains"][names[3]],new["domains"][names[3]])

    def test_frozen_portability(self):
        record = json.loads((ROOT/"results/neural.json").read_text())
        with tempfile.TemporaryDirectory() as folder:
            for name in ("taste","twin"):
                p = load(name)
                for version, key in [("encoder","neural"),("linear","linear")]:
                    model = Portable.read(ROOT/f"results/{name}_{version}.npz")
                    model.save(Path(folder)/"roundtrip.npz")
                    copy = Portable.read(Path(folder)/"roundtrip.npz")
                    ix = p.items.index.get_indexer(model.probes)
                    people = p.people("test")
                    hist = p.answers[np.ix_(people,ix)]
                    target = p.columns("test")
                    state = model.encode(hist)
                    pred = copy.predict(state,p.semantics().iloc[target])
                    self.assertTrue(np.isfinite(pred).all())
                    y = p.answers[np.ix_(people,target)]
                    loss = np.nanmean((y-pred)**2,axis=1).mean()
                    self.assertAlmostEqual(loss,record[name]["signed_test"][key],places=8)


if __name__ == "__main__":
    unittest.main()
