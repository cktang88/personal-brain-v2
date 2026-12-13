"""Learn one person's response function. No model calls or network after data setup."""
import numpy as np
import pandas as pd

from .data import load
from .design import probes
from .evaluate import selected, method
from .model import fit, Task
from .select import configuration


def unseen_task(panel, items, text_vectors=None):
    """Construct a new target bank without a single target outcome."""
    src = panel.columns("source")
    features = panel.semantics().iloc[src]
    if not items.index.is_unique or len(items.index.intersection(features.index)):
        raise ValueError("Need unique targets outside the history")
    target = items[features.columns].astype(float)
    if not (np.isfinite(target).all().all() and target.prior.between(1, 5).all()):
        raise ValueError("Invalid question features")
    both = pd.concat([features, target])
    history = panel.answers[np.ix_(panel.people("fit"), src)]
    if text_vectors is None:  # Optional MiniLM baseline, never used by the selected predictor.
        text_vectors = np.zeros((len(both), 1))
    return Task(history, target.prior.to_numpy(), None, both.drop(columns="prior").to_numpy(),
                text_vectors, both.prior.to_numpy())


class Brain:
    """Per-person state. Keep separate instances for separate people.

    The default interview is designed without knowing what will be predicted.
    Replace or extend the forecast set after any number of observations.
    """
    def __init__(self, panel="twin"):
        self.panel = load(panel)
        self.cfg = configuration(panel, False)
        p = self.panel
        planning = selected(fit(p, p.columns("dev"), False), self.cfg)
        self.source = p.items.iloc[p.columns("source")]
        self.order = probes(planning, self.cfg["design"], len(self.source))
        self.answers = {}

    def next_question(self):
        for j in self.order:
            key = self.source.index[j]
            if key not in self.answers:
                return key, self.source.text.iloc[j]
        return None

    def observe(self, item, score):
        if item not in self.source.index:
            raise KeyError(f"Not an interview question: {item}")
        if not 1 <= float(score) <= 5:
            raise ValueError("Use 1 through 5, with 5 the highest endorsement")
        self.answers[item] = float(score)

    def predict(self, questions=None):
        """Return expected ratings for standard targets or a new signed feature table."""
        if questions is None:
            questions = self.panel.semantics().iloc[self.panel.columns("test")]
        task = selected(unseen_task(self.panel, questions), self.cfg)
        obs = self.source.index.get_indexer(self.answers.keys())
        history = np.array([list(self.answers.values())])
        y = task.predict(obs, history, method(self.cfg, len(obs)))[0]
        return pd.Series(y, index=questions.index, name="prediction")

    def question(self, name, prior, **axes):
        """Encode an unasked question with sparse signed dimensions (see codebooks)."""
        row = dict.fromkeys(self.panel.semantics().columns, 0.)
        if set(axes) - row.keys() or any(not -2 <= x <= 2 for x in axes.values()):
            raise ValueError("Use known signed axes in [-2, 2]")
        row.update(prior=prior, **axes)
        return pd.DataFrame([row], index=[name])


def combine(local, direct):
    """Carry over the direct forecast's question means, blend personal deviations."""
    a, b = np.asarray(local, float), np.asarray(direct, float)
    if a.shape != b.shape or a.ndim != 2 or len(a) < 2:
        raise ValueError("Need matching batches, at least two people")
    return np.clip(b + .5 * ((a - a.mean(0)) - (b - b.mean(0))), 1., 5.)
