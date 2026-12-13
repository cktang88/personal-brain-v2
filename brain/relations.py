"""A portable interview state for questions with no known response distribution."""
import argparse
from dataclasses import dataclass

import numpy as np

from .data import ROOT
from .model import center, solve


@dataclass
class Interview:
    prompts: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    cov: np.ndarray

    @classmethod
    def fit(cls, prompts, answers):
        names = np.asarray(prompts,str)
        if len(names)!=len(set(names)) or len(names)!=answers.shape[1]:
            raise ValueError("Expected a unique name for every interview item")
        mu,x = center(answers)
        sd = x.std(0).clip(.01)
        z = x/sd
        return cls(names,mu,sd,z.T @ z/len(z))

    def encode(self, ratings):
        """Pad unanswered questions with NaN. A batch may share a missingness mask."""
        a = np.asarray(ratings,float)
        if (a.ndim not in (1,2) or a.shape[-1]!=len(self.prompts)
                or ((a<1)|(a>5)).any()):
            raise ValueError("Use one 1–5 rating per prompt, with NaN for unasked questions")
        mask = np.isfinite(a)
        seen = mask if a.ndim==1 else mask[0]
        if not np.all(mask==seen):
            return np.stack([self.encode(row) for row in a])
        out = np.zeros_like(a)
        if seen.any():
            x = (a[...,seen] - self.mean[seen]) / self.scale[seen]
            out[...,seen] = solve(self.cov[np.ix_(seen,seen)],x.T,.35).T
        return out

    def predict(self, state, prior, links):
        """One row per source and one column per target, aligned by source ID.

        Link values approximate the target's rating shift in response to a
        one-SD difference in each input, before accounting for other inputs.
        """
        table = links.loc[list(self.prompts),list(prior.index)]
        a = table.to_numpy(float)
        b = prior.to_numpy(float)
        if (not table.index.is_unique or not table.columns.is_unique or
            not np.isfinite(a).all() or not prior.between(1,5).all()):
            raise ValueError("Targets need a 1–5 prior and finite links to every prompt")
        return np.clip(b + np.asarray(state) @ a, 1., 5.)

    def save(self, path):
        np.savez_compressed(path,prompts=self.prompts,mean=self.mean,scale=self.scale,cov=self.cov)

    @classmethod
    def read(cls, path):
        with np.load(path,allow_pickle=False) as data:
            return cls(**dict(data))


def example():
    """A self-contained work-preferences interview. No personal data is saved."""
    import pandas as pd
    directory = ROOT/"studies/reversals"
    model = Interview.read(directory/"interview.npz")
    questions = pd.read_csv(directory/"rank_coverage.csv",index_col="item").text
    targets = pd.read_csv(directory/"work.csv",index_col="item").text
    prior = pd.read_csv(directory/"work_features.csv",index_col="item").prior
    links = sum(pd.read_csv(directory/f"work_{key}.csv",index_col="item") for key in "abc")/3
    return model,questions,targets,prior,links


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interview",action="store_true",help="Answer up to sixteen local prompts")
    args = parser.parse_args()
    if not args.interview:
        from studies.reversals.links import replay
        replay()
        return
    model,questions,targets,prior,links = example()
    answers = np.full(len(model.prompts),np.nan)
    print("Local only. 1 = strongly disagree, 5 = strongly agree. Enter skips, q ends early.")
    for i,k in enumerate(model.prompts):
        while True:
            a = input(f"{i+1}. {questions[k]}  ").strip().lower()
            if a in ("q","","1","2","3","4","5"):
                break
        if a=="q":
            break
        if a:
            answers[i] = int(a)
    prediction = model.predict(model.encode(answers),prior,links)
    print("Predicted self-ratings from 1 (untrue) to 5 (true). These are uncertain estimates.")
    for k,v in zip(prior.index,prediction,strict=True):
        print(f"{v:.2f}  (prior {prior[k]:.2f})  {targets[k]}")


if __name__=="__main__":
    main()
