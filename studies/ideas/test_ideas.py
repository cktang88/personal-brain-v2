"""Check the real assignment, score and label boundaries."""
import json
import unittest
import numpy as np
from .data import HERE, panel, stimuli, vectors
from .experiment import metrics, match, prepare, split_ideas


class IdeaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y,cls.arm,_,_,cls.split = panel()
        cls.z = vectors()
        a,b,cls.target = split_ideas(cls.z)
        cls.bank = np.r_[a,b]
        cls.rows,cls.support = prepare(cls.y,cls.arm,cls.split[2],cls.bank,cls.target)

    def test_identity_and_split(self):
        text,tags = stimuli()
        self.assertEqual(len(text),400)
        self.assertEqual(tags["human","baseline"],"Q11")
        self.assertEqual(tags["AI","baseline"],"Q23")
        self.assertEqual(len(self.y),1174)
        self.assertTrue((np.isfinite(self.y).sum(1)==20).all())
        self.assertFalse(np.isin(self.rows,self.split[0]).any())
        self.assertFalse(np.isin(self.rows,self.split[1]).any())
        self.assertLessEqual((self.z[self.bank]@self.z[self.target].T).max(),.9)
        self.assertFalse(np.isin(self.support,self.target).any())
        results = json.loads((HERE/"results.json").read_text())
        self.assertEqual(len(self.rows),results["test_people"])
        self.assertEqual(np.isfinite(self.y[np.ix_(self.rows,self.target)]).sum(),results["test_ratings"])

    def test_eligibility_is_value_blind(self):
        changed = self.y.copy()
        changed[:,self.target] = 6-changed[:,self.target]
        r,s = prepare(changed,self.arm,self.split[2],self.bank,self.target)
        np.testing.assert_array_equal(self.rows,r)
        np.testing.assert_array_equal(self.support,s)
        for k in (0,4,8):
            arm = self.arm[r]
            x = self.y[r[:,None],s[:,:k]]
            permutation = match(arm,x)
            self.assertTrue((permutation!=np.arange(len(r))).all())
            np.testing.assert_array_equal(arm[permutation],arm)

    def test_location_invariance_and_difference_identity(self):
        y = self.y[np.ix_(self.rows,self.target)]
        pred = self.y[self.rows[:,None],self.support].mean(1,keepdims=True) + 0.*y
        scores = metrics(y,pred)[0]
        np.testing.assert_allclose(scores,np.nanvar(y,axis=1,ddof=1),atol=1e-10)
        for v,s in zip(y,scores):
            a = v[np.isfinite(v)]
            i,j = np.triu_indices(len(a),1)
            self.assertAlmostEqual(s,.5*np.mean((a[i]-a[j])**2))
