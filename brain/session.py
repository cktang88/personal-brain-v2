"""Learn one person's response function. No model calls or network after data setup.

    brain = Brain("twin")
    while (q := brain.next_question()) is not None:
        key, text = q
        brain.observe(key, rating_for(text))   # 1-5, or brain.skip(key)
    brain.report().head()                      # largest personal shifts first
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from .data import PanelName, load
from .design import probes
from .evaluate import method, selected
from .model import Task, fit
from .select import configuration

__all__ = ["Brain", "combine", "unseen_task"]


def unseen_task(panel, items: pd.DataFrame, text_vectors=None) -> Task:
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
    return Task(
        history,
        target.prior.to_numpy(),
        None,
        both.drop(columns="prior").to_numpy(),
        text_vectors,
        both.prior.to_numpy(),
    )


class Brain:
    """Per-person state. Keep separate instances for separate people.

    The default interview is designed without knowing what will be predicted.
    Replace or extend the forecast set after any number of observations.
    """

    def __init__(self, panel: PanelName = "twin"):
        self.name = panel
        self.panel = load(panel)
        self.cfg = configuration(panel, False)
        p = self.panel
        planning = selected(fit(p, p.columns("dev"), False), self.cfg)
        self.source = p.items.iloc[p.columns("source")]
        self.order = probes(planning, self.cfg["design"], len(self.source))
        self.answers: dict[str, float] = {}
        self.skipped: set[str] = set()
        self._default: Task | None = None

    # ------------------------------------------------------------------ interview

    def next_question(self) -> tuple[str, str] | None:
        """The next planned question as ``(key, text)``, or ``None`` when exhausted."""
        for j in self.order:
            key = self.source.index[j]
            if key not in self.answers and key not in self.skipped:
                return key, self.source.text.iloc[j]
        return None

    def observe(self, item: str, score: float) -> None:
        """Record a 1–5 answer (5 is the highest endorsement)."""
        if item not in self.source.index:
            raise KeyError(f"Not an interview question: {item}")
        if not 1 <= float(score) <= 5:
            raise ValueError("Use 1 through 5, with 5 the highest endorsement")
        self.skipped.discard(item)
        self.answers[item] = float(score)

    def skip(self, item: str) -> None:
        """Move past a question without answering it. Skips carry no evidence."""
        if item not in self.source.index:
            raise KeyError(f"Not an interview question: {item}")
        self.skipped.add(item)

    def undo(self) -> str | None:
        """Forget the most recent answer and return its key."""
        if not self.answers:
            return None
        key = next(reversed(self.answers))
        del self.answers[key]
        return key

    @property
    def progress(self) -> tuple[int, int]:
        """(questions answered, questions available)."""
        return len(self.answers), len(self.source)

    # ------------------------------------------------------------------ forecasts

    def _task(self, questions: pd.DataFrame | None) -> tuple[Task, pd.Index]:
        if questions is None:
            if self._default is None:
                targets = self.panel.semantics().iloc[self.panel.columns("test")]
                self._default = selected(unseen_task(self.panel, targets), self.cfg)
                self._targets = targets.index
            return self._default, self._targets
        return selected(unseen_task(self.panel, questions), self.cfg), questions.index

    def predict(self, questions: pd.DataFrame | None = None) -> pd.Series:
        """Return expected ratings for standard targets or a new signed feature table."""
        task, index = self._task(questions)
        obs = self.source.index.get_indexer(self.answers.keys())
        history = np.array([list(self.answers.values())])
        y = task.predict(obs, history, method(self.cfg, len(obs)))[0]
        return pd.Series(y, index=index, name="prediction")

    def report(self, questions: pd.DataFrame | None = None) -> pd.DataFrame:
        """Predictions with wording and prior, sorted by size of the personal shift."""
        pred = self.predict(questions)
        if questions is None:
            prior = self.panel.semantics().prior.loc[pred.index]
            text = self.panel.items.text.loc[pred.index]
        else:
            prior = questions.prior
            text = questions.get("text", pd.Series("", index=questions.index))
        out = pd.DataFrame({"prediction": pred, "prior": prior, "text": text})
        out["shift"] = out.prediction - out.prior
        return out.iloc[np.argsort(-out["shift"].abs().to_numpy(), kind="stable")]

    def question(self, name: str, prior: float, **axes: float) -> pd.DataFrame:
        """Encode an unasked question with sparse signed dimensions (see codebooks)."""
        row = dict.fromkeys(self.panel.semantics().columns, 0.0)
        if set(axes) - row.keys() or any(not -2 <= x <= 2 for x in axes.values()):
            raise ValueError("Use known signed axes in [-2, 2]")
        row.update(prior=prior, **axes)
        return pd.DataFrame([row], index=[name])

    # ------------------------------------------------------------------ persistence

    def to_dict(self) -> dict[str, Any]:
        """A JSON-compatible snapshot of this person's interview."""
        return {"panel": self.name, "answers": dict(self.answers), "skipped": sorted(self.skipped)}

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> Brain:
        brain = cls(state["panel"])
        for key, value in state.get("answers", {}).items():
            brain.observe(key, value)
        for key in state.get("skipped", []):
            brain.skip(key)
        return brain

    def save(self, path) -> None:
        with open(path, "w") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path) -> Brain:
        with open(path) as handle:
            return cls.from_dict(json.load(handle))


def combine(local, direct):
    """Carry over the direct forecast's question means, blend personal deviations."""
    a, b = np.asarray(local, float), np.asarray(direct, float)
    if a.shape != b.shape or a.ndim != 2 or len(a) < 2:
        raise ValueError("Need matching batches, at least two people")
    return np.clip(b + 0.5 * ((a - a.mean(0)) - (b - b.mean(0))), 1.0, 5.0)
