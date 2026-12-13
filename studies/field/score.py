"""Transfer to a new setting, compared on the exact same information budget."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from brain.data import fetch
from brain.evaluate import draws
from brain.field import Field
from studies.frontier.panel import fetch as fetch_wave

HERE = Path(__file__).parent


def proxy():
    keys = [f"QID{q}_{j}" for j in range(1,5) for q in (288,289)]
    early = pd.read_csv(fetch("twin.csv"), usecols=["pid", *keys]).set_index("pid")
    late = pd.read_csv(fetch_wave("wave4_response.csv"), usecols=["pid", *keys]).set_index("pid")
    assert early.index.is_unique and late.index.is_unique and set(early.index) == set(late.index)
    x = np.stack([a.loc[early.index,keys].to_numpy(float).reshape(-1,4,2)
                  for a in [early,late]], axis=2)
    assert np.isin(x, np.arange(1,8)).all()
    idx = np.random.default_rng(7301).permutation(len(x))
    return x, np.array([[-1,1]]), idx[:1300], idx[1600:], ["bicycles","alcohol","plants","pesticides"]


def grouped_regression(x, a, test, op, mode):
    # Each reference domain takes a turn as the outcome. The mean of the
    # remaining early domains is the history. Only training people enter.
    inputs, outputs = [], []
    x = x - x.mean(0)
    for j in range(x.shape[1]):
        inputs.append(np.delete(x[:,:,0], j, axis=1).mean(1))
        outputs.append(x[:,j,1])
    z, y = np.vstack(inputs), np.vstack(outputs)
    query = (test[:,:,0] - a[:,0]).mean(1)
    if mode == "differences":
        z, y, query = z@op.T, y@op.T, query@op.T
    if mode == "target_difference":
        y = y@op.T
    pred = query @ np.linalg.solve(z.T @ z / len(z) + .05*np.eye(z.shape[1]), z.T@y/len(z))
    return pred if mode != "points" else pred @ op.T


def study(x, op, train, test, names):
    # Targets in another domain cannot enter fitting, including item means.
    by_method, by_domain = {}, {}
    effects = x@op.T
    for j,name in enumerate(names):
        bank = np.delete(x[train], j, axis=1)
        source = np.delete(x[test], j, axis=1)
        f = Field.fit(bank @ op.T)
        past = source[:,:,0] @ op.T
        observations = [(d,0,k,past[:,d,k]) for d in range(past.shape[1]) for k in range(len(op))]
        transfer, _ = f.condition(observations)
        all_points = grouped_regression(bank, bank.mean(0), source, op, "points")
        change_only = grouped_regression(bank, bank.mean(0), source, op, "differences")
        # Sanity check: for identical input features and regularization,
        # differencing outputs commutes with least squares.
        equivalent = grouped_regression(bank, bank.mean(0), source, op, "target_difference")
        np.testing.assert_allclose(all_points, equivalent, atol=1e-9)
        y = effects[test,j,1]
        ref = f.mean[:,1].mean(0)
        preds = {"no_person": np.zeros_like(y), "raw_points": all_points, "changes": change_only,
                 "field": transfer, "unshrunk": (past - f.mean[:,0]).mean(1),
                 "same_object_early_oracle": effects[test,j,0] - ref}
        by_domain[name] = {}
        for label, pred in preds.items():
            error = y - (pred + ref)
            # Identity-specific MSE, algebraically the mean squared error
            # of predictions of all person-pair differences divided by two.
            # Target mean cancellation occurs in scoring, never prediction.
            relative = ((error-error.mean(0))**2).mean(1)*len(test)/(len(test)-1)
            raw = (error**2).mean(1)
            by_method.setdefault(label, []).append((relative,raw,error))
            by_domain[name][label] = float(relative.mean())
    # Re-center under each participant bootstrap to preserve the pairwise metric.
    w = draws(len(test))
    scores, bootstrap = {}, {}
    for label, runs in by_method.items():
        err = np.concatenate([t[2] for t in runs],axis=1)
        v = (w@(err*err)-(w@err)**2).mean(1)*len(test)/(len(test)-1)
        bootstrap[label] = v
        scores[label] = {"individual_mse": float(err.var(0,ddof=1).mean()),
                         "raw_mse": float((err*err).mean())}
    for label in scores:
        gain = bootstrap[label] - bootstrap["field"]
        scores[label]["gain_of_field_ci"] = np.quantile(gain,[.025,.975]).tolist()
    return dict(training_people=len(train), test_people=len(test), scores=scores, domains=by_domain,
                observed_ratings=(x.shape[1]-1)*x.shape[-1], target_coordinates=len(op))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, help="Folder containing completed local participant files")
    parser.add_argument("--bank", choices=["stimuli", "function"], default="stimuli")
    args = parser.parse_args()
    if args.responses:
        from .collect import dataset
        result = study(*dataset(args.responses, args.bank))
    else:
        result = study(*proxy())
        (HERE/"proxy.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
