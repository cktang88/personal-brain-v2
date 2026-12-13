"""Shared inputs: the same people, interview questions and local forecasts the main study uses."""
import numpy as np

from brain.data import load
from brain.design import probes
from brain.evaluate import method, selected
from brain.model import fit
from brain.select import configuration


def inputs(name, part, budget=16, people=None):
    """part='dev': dev people on dev blocks (for tuning). part='test': the frozen main evaluation.

    Returns a dict with the panel, source indices asked, target indices, histories (people x
    budget), truth (people x targets; only for scoring), wording priors and the selected local
    model's forecasts. Target answers never enter anything but ``truth``.
    """
    p = load(name)
    cfg = configuration(name, False)
    src, tgt = p.columns("source"), p.columns(part)
    task = selected(fit(p, tgt, False), cfg)
    order = probes(task, cfg["design"], 64)[:budget]
    who = p.people(part)
    if people is not None:
        who = who[:people]
    h = p.answers[np.ix_(who, src[order])]
    # Reference respondents' average answer to each interview question (no target data).
    means = np.nanmean(p.answers[np.ix_(p.people("fit"), src[order])], axis=0)
    items = p.items
    return {
        "panel": p,
        "people": who,
        "asked": src[order],
        "targets": tgt,
        "questions": list(zip(items.text.iloc[src[order]], items.block.iloc[src[order]])),
        "target_items": list(zip(items.text.iloc[tgt], items.block.iloc[tgt])),
        "history": h,
        "means": means,
        "truth": p.answers[np.ix_(who, tgt)],
        "prior": p.semantics().prior.to_numpy()[tgt],
        "local": task.predict(order, h, method(cfg, budget)),
        "groups": items.block.to_numpy()[tgt],
        "levels": items.levels.to_numpy()[tgt],
    }


def mse(truth, pred):
    """Per-person MSE (averaged within person first, as in the main study)."""
    return np.nanmean((truth - pred) ** 2, axis=1)
