"""Compare the frozen forecasts to the same target-blind random probe set."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from brain.data import load
from brain.evaluate import interval, match, measure, method, selected
from brain.model import fit
from brain.select import configuration
from .prompts import sample

HERE = Path(__file__).parent


def main():
    panel = load("twin")
    people, questions, targets = sample(panel)
    source = panel.columns("source")
    j = np.array([np.flatnonzero(source == q).item() for q in questions])
    h = panel.answers[np.ix_(people, questions)]
    cfg = configuration("twin", False)
    task = selected(fit(panel, targets, False), cfg)
    llm = pd.read_csv(HERE / "forecasts.csv", header=None, index_col=0)
    assert list(llm.index) == [f"p{i:02}" for i in range(96)]
    assert llm.shape == (96, 12) and ((llm >= 1) & (llm <= 5)).all().all()
    predictions = {name: task.predict(j, h, m) for name, m in
                   [("selected", method(cfg, 16)), ("prior", "prior"),
                    ("no_cohort", "personal:anchored"), ("style", "style")]}
    predictions["direct_model"] = llm.to_numpy()
    # Preserve each forecast's deviation and substitute just the shared level.
    # Diagnostic of marginal bias, uses predictions only, no response labels.
    for name in ("selected", "direct_model"):
        p = predictions[name]
        predictions[name + "_common_prior"] = np.clip(p - p.mean(0) + task.base, 1., 5.)
    groups, levels = panel.items.block.values[targets], panel.items.levels.values[targets]
    truth = panel.answers[np.ix_(people, targets)]
    stats = {name: measure(truth, p, groups, levels) for name, p in predictions.items()}
    out = dict(n=len(people), cells=int(np.isfinite(truth).sum()),
               questions=panel.items.index[questions].tolist(), targets=panel.items.index[targets].tolist(),
               scores={})
    for name, data in stats.items():
        out["scores"][name] = {k: float(v.mean()) for k, v in data.items()}
        out["scores"][name]["matched"] = match(h, truth, predictions[name], groups)
        out["scores"][name]["mse_minus_selected"] = interval(data["mse"] - stats["selected"]["mse"])
        print(name, out["scores"][name]["mse_minus_selected"], data["exact"].mean())
    (HERE / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
