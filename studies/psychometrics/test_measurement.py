"""Numerical and information checks using the pinned Twin survey."""
import json
import unittest

import numpy as np

from brain.data import load
from brain.graded import Bank, CATEGORIES, GRID, PRIOR, calibrate, gain, objective
from studies.psychometrics.measurement import HERE, Transfer, keys, replay


class MeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = p = load("twin")
        src = p.columns("source")
        cls.names = names = p.items.index[src]
        cls.fit = p.answers[np.ix_(p.people("fit"),src)]
        cls.test = p.answers[np.ix_(p.people("test"),src)]
        record = json.loads((HERE/"measurement.json").read_text())
        cls.j = j = names.get_indexer(record["anchors"])
        cls.transfer = Transfer(p,names,j,cls.fit[:,j])
        params = np.array([record["item_parameters"][key] for key in names])
        v = np.c_[np.log(params[:,0]),params[:,1],np.log(np.diff(params[:,1:],axis=1))]
        cls.bank = Bank(*keys(names),v)
        cls.eligible = ~np.isin(np.arange(len(names)), j)

    def test_gradient_on_reference_responses(self):
        i = self.bank.dimension==0
        x = 3+(self.fit[:150,i]-3)*self.bank.orientation[i]
        indicators = (x[:,:,None]==CATEGORIES).reshape(len(x),-1).astype(float)
        vec = self.bank.params[i].ravel()
        _,grad = objective(vec,indicators)
        for direction in np.eye(len(vec))[::3]:
            plus = objective(vec+1e-5*direction,indicators)[0]
            minus = objective(vec-1e-5*direction,indicators)[0]
            self.assertAlmostEqual((plus-minus)/2e-5,grad @ direction,places=5)

    def test_keys_calibration_and_curves(self):
        model = self.bank
        self.assertEqual(len(self.names),68)
        self.assertEqual(self.eligible.sum(),52)
        self.assertTrue((model.prob>0).all())
        np.testing.assert_allclose(model.prob.sum(2),1.)
        self.assertTrue((model.orientation*np.diff(model.mean[:,[0,-1]],axis=1).ravel()>0).all())
        i = model.dimension==0
        x = 3+(self.fit[:,i]-3)*model.orientation[i]
        np.testing.assert_allclose(calibrate(x),model.params[i],atol=1.e-4)

    def test_variance_reduction_by_direct_enumeration(self):
        bank = self.bank
        f = self.transfer.functions(bank,self.j)
        i = np.flatnonzero(self.eligible)[0]
        trait = bank.dimension[i]
        likelihood = bank.prob[i]
        x = f[trait]
        def variance(weights):
            return np.sum(weights @ (x**2)-(weights @ x)**2)
        change = variance(PRIOR)
        for p in likelihood.T:
            joint = PRIOR*p
            change -= joint.sum()*variance(joint/joint.sum())
        actual = gain(PRIOR[None],likelihood[None],x)[0,0]
        self.assertAlmostEqual(actual,change,places=10)
        self.assertGreater(actual,0.)

    def test_no_access_to_omitted_ratings(self):
        bank = self.bank
        for functions in [None,self.transfer.functions(bank,self.j)]:
            def survey(y):
                return next(replay(bank,y,self.eligible,(16,),functions=functions))
            path,visible,post = survey(self.test[:25])
            masked = np.where(visible!=0,visible,np.nan)
            again,_,updated = survey(masked)
            np.testing.assert_array_equal(path,again)
            np.testing.assert_allclose(post,updated)
            self.assertTrue(self.eligible[path].all())
            self.assertTrue(all(len(set(row))==16 for row in path))
            np.testing.assert_allclose(post.sum(2),1.)
            self.assertTrue(np.isnan(masked[:,self.j]).all())

    def test_input_link_compatibility(self):
        from brain.relations import Interview
        from studies.reversals.run import HERE as LINKS
        old = Interview.read(LINKS/"interview.npz")
        np.testing.assert_allclose(self.transfer.mu,old.mean)
        np.testing.assert_array_equal(old.prompts,self.names[self.j])
        for key,raw in [("early_mse","policy_mse"),("assignment","policy_assignment")]:
            archive = json.loads((LINKS/"links.json").read_text())
            achieved = json.loads((HERE/"measurement.json").read_text())
            self.assertAlmostEqual(archive["links"]["scores"]["conditioned"][key],
                                   achieved["observed_anchors"][raw],places=10)


if __name__=="__main__":
    unittest.main()
