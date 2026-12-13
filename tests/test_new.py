"""Separation, portability, numerical identities and ties using human panels."""
import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from brain.data import load
from brain.discovery import residual_modes
from brain.rank_design import coverage, ranking_bank
from brain.relations import Interview, example
from studies.discovery.run import predict, prepare, train
from studies.reversals.links import estimates, transfer
from studies.reversals.run import Repeated, Replay, auc_influence


class DiscoveryTests(unittest.TestCase):
    def test_withholding(self):
        for name in ("twin","taste"):
            p = load(name)
            masked = p.answers.copy()
            masked[p.people("test")] = np.nan
            masked[:,p.columns("test")] = np.nan
            def build(panel):
                j,mu,sd,g = prepare(panel)
                h,trace = g.fit()
                return train(panel,j,mu,sd,g,h),trace
            before,first = build(p)
            after,second = build(replace(p,answers=masked))
            self.assertEqual(first,second)
            for key in ("basis","weights","indices"):
                np.testing.assert_allclose(before[key],after[key])
            t = p.columns("test")
            empty = np.full((1,len(before["indices"])),np.nan)
            np.testing.assert_allclose(predict(before,empty,t)[0],before["prior"][t])

    def test_proposals_cannot_see_dev_labels(self):
        p = load("twin")
        _,_,_,g = prepare(p)
        g2 = replace(g,labels=np.full_like(g.labels,np.nan))
        a,b = (list(v.proposals(v.base,set())) for v in [g,g2])
        for (name,x),(other,y) in zip(a,b,strict=True):
            self.assertEqual(name,other)
            np.testing.assert_allclose(x,y)
        _,s = residual_modes(g.base[g.train],g.other,g.history)
        self.assertTrue((s>0).all())


class PreferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = load("twin")
        cls.replay = Replay(cls.panel)
        cls.j = coverage(cls.replay.reference,16)

    def test_auc_matches_explicit_pair_comparison_including_ties(self):
        rep = Repeated(self.panel)
        score = self.replay.history[:, self.j[0]]
        for y in rep.stable.T:
            a,b = y>0, y<0
            diff = score[a,None]-score[b]
            expected = ((diff>0)+.5*(diff==0)).mean()
            estimate,influence = auc_influence(score,a,b)
            self.assertAlmostEqual(expected,estimate)
            self.assertAlmostEqual(influence.mean(),0.)

    def test_rank_invariance(self):
        y = self.replay.reference[:20]
        np.testing.assert_allclose(ranking_bank(y),ranking_bank(np.exp(y)))

    def test_offline_interview_reproduces_study(self):
        p,m,j = self.panel,self.replay,self.j
        model,q,targets,prior,links = example()
        keys = p.items.index[m.source[j]]
        self.assertEqual(list(q.index),list(model.prompts))
        self.assertEqual(list(keys),list(model.prompts))
        self.assertEqual(list(prior.index),list(targets.index))
        obs = m.history[:,j]
        state = model.encode(obs)
        from studies.reversals.run import HERE
        features = pd.read_csv(HERE/"work_features.csv",index_col="item")
        study = transfer(p,m,j,features,estimates("work",keys,features.index))
        np.testing.assert_allclose(model.predict(state,prior,links),study["conditioned"],atol=1e-12)
        np.testing.assert_allclose(model.predict(model.encode(np.full(16,np.nan)),prior,links),prior)
        with self.assertRaises(ValueError):
            model.encode([6.]*16)
        # At every prefix answers have the effect of refitting on those items alone.
        x = obs[0].copy()
        for k in (1,4,8,15):
            x[k:]=np.nan
            x[:k]=obs[0,:k]
            sub = Interview.fit(keys[:k],m.reference[:,j[:k]])
            np.testing.assert_allclose(model.encode(x)[:k],sub.encode(x[:k]),atol=1e-12)
            self.assertFalse(np.any(model.encode(x)[k:]))
