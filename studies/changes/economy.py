"""Paired transfer test. Fit and elicit without reading either target schedule."""
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

from brain.contrast import Contrast
from brain.data import fetch
from brain.evaluate import interval
from .programs import programs, RISK, TIME

HERE = Path(__file__).parent
QIDS = {"risk": [(250, 276), (251, 277), (252, 278)],
        "time": [(84, 246), (244, 247), (245, 248)]}


def columns(domain, stake_index):
    """Align rows by real consequences, not row number."""
    catalog = json.loads(fetch("twin.json").read_bytes())
    paired = []
    for arm, qid in enumerate(QIDS[domain][stake_index]):
        q = next(q for q in catalog if q["QuestionID"] == f"QID{qid}"
                 and q["QuestionType"] == "Matrix")
        row = {}
        for text, name in zip(q["Rows"], q["csv_columns"], strict=True):
            nums = [float(x.replace("$", "")) for x in re.findall(r"-?\$[\d.]+", text)]
            if domain == "risk":
                expected = [3., 5., 5.][stake_index] * (1-2*arm)
                coordinate = nums[0] - expected
            else:
                coordinate = nums[0]-nums[1]
                assert nums[0] == 6+2*stake_index
            assert coordinate not in row
            row[coordinate] = name
        paired.extend(row[key] for key in (RISK if domain == "risk" else TIME))
    return paired


def read(domain, stakes, people):
    keys = sum((columns(domain, k) for k in stakes), [])
    frame = pd.read_csv(fetch("twin.csv"), usecols=keys)
    values = frame[keys].iloc[people].to_numpy()
    assert np.isin(values, [1, 2]).all()
    return (values == 1).astype(float)


def analog(model, x, target, paths):
    """Use only revealed answers for each person, with the same empirical posterior."""
    out = np.empty((len(x), target.shape[1]))
    for j in np.unique(paths, axis=0):
        mask = (paths == j).all(1)
        key, ids = np.unique(x[mask][:,j], axis=0, return_inverse=True)
        w = np.stack([model.posterior(dict(zip(j, bits))) for bits in key])
        out[mask] = (w @ target)[ids]
    return out


def predict(domain):
    order = np.random.default_rng(7301).permutation(2058)
    historical = read(domain, [0, 1], order)
    target6, probe8 = np.split(historical, 2, axis=1)
    x, y = probe8[:1300], target6[:1300]
    h = probe8[1300:]
    width = x.shape[1]
    eye = np.eye(width//2)
    delta = np.c_[-eye, eye]
    objective = y @ delta.T
    design = Contrast(x, objective)
    levels = Contrast(x, y)
    forecasts = {"pooled": np.tile(y.mean(0), (len(h), 1))}
    paths = {}
    for key in ("lookahead", "greedy", "fixed", "level_design"):
        base = levels if key == "level_design" else design
        policy = key if key != "level_design" else "lookahead"
        _, path, w = base.replay(h, policy)
        forecasts[key] = w @ y
        paths[key] = path
    j = design.fixed
    z = x[:, j] - x[:, j].mean(0)
    coef = np.linalg.solve(z.T@z + np.eye(len(j)), z.T@(y-y.mean(0)))
    forecasts["linear_fixed"] = np.clip(y.mean(0)+(h[:, j]-x[:, j].mean(0))@coef, 0, 1)
    # Restrict even the caller's visible data to the elicitation schedule.
    hidden = np.c_[np.full_like(h, np.nan), h]
    rules = programs(domain)
    available = list(range(width, width*2))
    forecasts["no_cohort"], _, _ = rules.replay(hidden, available, delta)
    rules.fit(historical[:1300])
    for robust in (True, False):
        name = "robust" if robust else "nominal"
        p, path, w = rules.replay(hidden, available, delta, robust=robust)
        forecasts[name], paths[name] = p, path - width
        if robust:
            bounds = (w @ rules.low, w @ rules.high)
    # Same three answers for the two different mechanisms.
    forecasts["analog_same"] = analog(design, h, y, paths["robust"])
    raw = forecasts["robust"]
    ref = forecasts["analog_same"]
    # Unseen volunteer responses at $6 validate whether program deviations
    # are portable, never touching $10. Fit one bounded global blend.
    val6 = target6[1300:1600]
    offset = (raw[:300]-ref[:300]) @ delta.T
    residual = (val6-ref[:300]) @ delta.T
    alpha = float(np.clip((offset*residual).sum() / max((offset**2).sum(), 1e-8), 0, 1))
    forecasts["hybrid"] = ref + alpha*(raw-ref)
    # A concrete non-identification witness from the prior, before any answers.
    examples = [rules.witness({}, i) for i in range(width)]
    witness = max((e for e in examples if e), key=lambda e: e["mass"])
    info = {"fixed_indices": list(map(int, design.fixed)), "fixed_subsets_searched": sum(
                len(key) == 3 for key in design.cost), "hybrid_program_weight": alpha,
            "rules": len(rules.future), "historical_signatures": len(rules.history),
            "witness": witness, "average_alias_width": float((bounds[1]-bounds[0])[300:].mean()),
            "query_ids": columns(domain, 1),
            "path_counts": {k: len(np.unique(v[300:],axis=0)) for k,v in paths.items()},
            "paths": {k: np.unique(v[300:],axis=0).tolist() for k,v in paths.items()}}
    return design, y, h[300:], delta, {k: p[300:] for k,p in forecasts.items()}, info


def scores(p, truth, delta):
    actual, forecast = truth @ delta.T, p @ delta.T
    err = (actual - forecast)**2
    return {"change_mse": err.mean(1), "brier": ((truth-p)**2).mean(1),
            "accuracy": (.5+.5*np.sign(p-.5)*(2*truth-1)).mean(1)}


def study(domain):
    design, train, h, delta, preds, info = predict(domain)
    people = np.random.default_rng(7301).permutation(2058)[1600:]
    truth = read(domain, [2], people)
    rows = {key: scores(p, truth, delta) for key,p in preds.items()}
    rng = np.random.default_rng(4237)
    random = []
    for _ in range(256):
        j = rng.choice(h.shape[1], 3, replace=False)
        y = analog(design, h, train, np.tile(j, (len(h),1)))
        random.append(scores(y,truth,delta))
    rows["random"] = {k: np.mean([d[k] for d in random], 0) for k in random[0]}
    change = truth @ delta.T
    info.update(people=len(people), decisions=truth.size, strict_changes=int((change!=0).sum()),
                zero_change_mse=float((change**2).mean()), scores={}, gains={})
    for key, values in rows.items():
        entry = {k: float(v.mean()) for k,v in values.items()}
        if key in preds:
            pred = preds[key] @ delta.T
            # Directional accuracy among actual changes, ties half.
            entry["direction"] = float((.5+.5*np.sign(change*pred))[change!=0].mean())
            entry["false_change_mse"] = float((pred**2)[change==0].mean())
        info["scores"][key] = entry
    for key in ("lookahead", "robust", "hybrid"):
        info["gains"][key] = {}
        for alt, values in rows.items():
            diff = values["change_mse"]-rows[key]["change_mse"]
            info["gains"][key][alt] = dict(**interval(diff), better=int((diff>1e-10).sum()))
    return info


if __name__ == "__main__":
    out = {}
    for domain in QIDS:
        result = study(domain)
        print(domain, result["hybrid_program_weight"], result["average_alias_width"],
              result["strict_changes"], result["fixed_indices"])
        print(pd.DataFrame(result["scores"]).T.round(5), flush=True)
        out[domain] = result
    (HERE / "economic.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
