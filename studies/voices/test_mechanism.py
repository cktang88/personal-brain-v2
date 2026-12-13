from dataclasses import replace
import unittest

import numpy as np

from brain.correction import Challenge
from brain.data import load
from brain.narrative import normalize, voices, gram, leave_one_out, orthogonal
from studies.reversals.run import Replay
from .correct import inputs
from .correction_packets import remaining


class CorrectionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = load("twin")
        cls.bank,_,cls.forecasts,cls.actual,_,_,cls.target=inputs(cls.p)

    def test_cold_task_blind_to_all_target_labels(self):
        masked = self.p.answers.copy()
        masked[:,self.target] = np.nan
        other = replace(self.p,answers=masked)
        bank,_,_,_,_,_,_ = inputs(other)
        np.testing.assert_allclose(bank.y,self.bank.y)
        self.assertEqual(len(set(remaining())),288)

    def test_only_asked_questions_matter(self):
        w = self.bank.start(self.forecasts[:8])
        obs = self.actual[:8]
        z = np.arange(len(obs))
        respond = lambda a:lambda j:a[z,j]
        predictions,path,_ = self.bank.replay(w,respond(obs),(4,))
        partial = np.full_like(obs,np.nan)
        partial[z[:,None],path] = obs[z[:,None],path]
        duplicate,p2,_ = self.bank.replay(w,respond(partial),(4,))
        np.testing.assert_array_equal(path,p2)
        np.testing.assert_allclose(predictions[4],duplicate[4])
        self.assertTrue(all(len(np.unique(r))==4 for r in path))

    def test_one_step_information_and_path_independence(self):
        bank = self.bank
        w = bank.start(self.forecasts[:3])
        def variance(prob):
            return prob@(bank.y**2).sum(1)-((prob@bank.y)**2).sum(1)
        j=np.arange(3)
        gain = bank.gain(w)[j,j]
        after = sum((w@bank.channel[:,:,r])[j,j] * variance(
            bank.update(w,j,np.full(3,r+1))) for r in range(5))
        np.testing.assert_allclose(gain,variance(w)-after,atol=1e-12)
        a,b=np.arange(16),np.arange(15,-1,-1)
        def replay(seq):
            return bank.replay(w,lambda i:self.actual[j,i],(16,),np.tile(seq,(3,1)))[0][16]
        np.testing.assert_allclose(replay(a),replay(b),atol=1e-12)

    def test_residualization_algebra(self):
        x=normalize(self.bank.x[:80],60)
        v=normalize(self.bank.y[:80],60)
        r,h=leave_one_out(x,60,1.)
        self.assertTrue(np.allclose(np.diag(r),1.))
        a = np.vstack([r@v[:60],v[60:]-h@v[:60]])
        ref = gram(a,60)
        np.testing.assert_allclose(orthogonal(gram(v,60),r,h),ref/np.diag(ref).mean(),atol=1e-11)
        # A reversed ideal/ought order negates only their contrast.
        e = self.bank.y[:80].reshape(80,3,-1)
        shared,gap,present = voices(e,60)
        other = voices(e[:,[1,0,2]],60)
        for lhs,rhs in zip((shared,-gap,present),other):
            np.testing.assert_allclose(lhs,rhs,atol=1e-10)
