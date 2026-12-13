"""Run from the checkout with python -m studies.frontier.run."""
import argparse
import json
import os
from pathlib import Path

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np

from .learn import experiment, rps
from .metrics import evaluate
from .panel import DEV, FIT, panel
from .recent import gemini38, intersection, sonnet55

ROOT = Path(__file__).resolve().parent


def save(name, data):
    path = ROOT / name
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Score the fixed held-out people")
    parser.add_argument("--recent", action="store_true", help="Also evaluate partial-panel releases")
    args = parser.parse_args()
    if args.recent and not args.test:
        parser.error("--recent requires --test to evaluate the archived test subsets")
    views, y, repeat, sim, strata, idx = panel(test=args.test)
    split = FIT + DEV
    # Replace held-out outcomes with NaNs to expose accidental use during training.
    train_dev = y.copy()
    train_dev[split:] = np.nan
    predictions, tuning, weights = experiment(views, train_dev, sim)
    validation = {k: rps(p[:DEV], y[FIT:split]).mean() for k, p in predictions.items()}
    winner = min(validation, key=validation.get)
    print("Validation winner", winner, validation[winner], flush=True)
    save("validation.json", {"winner": winner, "rps": validation, "tuning": tuning,
                             "kernel_weights": weights})
    if not args.test:
        return
    test = {k: p[DEV:] for k, p in predictions.items()}
    test["previous_answer"] = repeat[split:]
    scores = evaluate(test, y[split:], strata[split:])
    save("test.json", scores)
    if args.recent:
        for name, loader in [("gemini38", gemini38), ("sonnet55", sonnet55)]:
            subset = loader()
            subset_preds, mask, info, equal = intersection(name, subset, idx, y, test)
            overlap = evaluate(subset_preds, y[split:][mask], strata[split:][mask])

            matched = evaluate(equal, y[split:][mask], strata[split:][mask])

            # Exploratory sensitivity check. Hold out the entire published subset.
            views2, y2, repeat2, sim2, strata2, idx2 = panel(test=True, holdout=list(subset))
            masked = y2.copy()
            masked[split:] = np.nan
            pred2, tuned, _ = experiment(views2, masked, sim2, trees=False)
            test2 = {k: p[DEV:] for k, p in pred2.items()}
            test2[name] = np.stack([subset[i] for i in idx2[split:]])
            test2["previous_answer"] = repeat2[split:]
            extra = evaluate(test2, y2[split:], strata2[split:])
            save(name + ".json", {"intersection": overlap, "calibration": info,
                                  "matched_budget": matched, "exploratory": extra,
                                  "exploratory_regularization": {k: v["best"] for k, v in tuned.items()}})


if __name__ == "__main__":
    main()
