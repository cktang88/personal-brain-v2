"""A single disambiguating observation at the new stake. See plan.md."""
import json

import numpy as np

from brain.evaluate import interval
from .economy import HERE, read, programs


def experiment(domain):
    # These volunteers were development people earlier. None of their $10
    # choices were used in the preceding test, fit or design procedures.
    rows = np.random.default_rng(7301).permutation(2058)[:1600]
    archive = read(domain, [0,1], rows)
    r = programs(domain).fit(archive[:1300])
    h = archive[1300:]
    m = r.target.shape[1]//2
    delta = np.c_[-np.eye(m), np.eye(m)]
    assess = delta[::2]
    available = np.flatnonzero(~np.any(assess, axis=0))
    original = list(range(2*m, 4*m))
    _, probes, _ = r.replay(h, original, assess, robust=True)
    plan = {}
    for i, path in enumerate(probes):
        answers = dict(zip(path, h[i,path]))
        key = tuple(answers.items())
        if key in plan:
            plan[key]["rows"].append(i)
            continue
        j = r.challenge(answers, original, assess, robust=True)
        plan[key] = dict(rows=[i], old=j, same={
            k: r.resolve(answers, available, assess, k)
            for k in ("alias", "ordinary", "uncertainty")})
    # All choices of interventions fixed before accessing any new-stake data.
    new = read(domain, [2], rows[1300:])
    options = ["three", "extra_old", "alias", "ordinary", "uncertainty"]
    pred = {k: np.empty_like(new) for k in options}
    probes_used = []
    for key, record in plan.items():
        ids, j = np.array(record["rows"]), record["old"]
        pred["three"][ids] = r.posterior(dict(key)) @ r.target
        conditional = np.stack([r.posterior(dict([*key, (j,z)])) @ r.target for z in [0,1]])
        pred["extra_old"][ids] = conditional[h[ids, j].astype(int)]
        for strategy, (index, values) in record["same"].items():
            assert index in available
            pred[strategy][ids] = values[new[ids,index].astype(int)]
        probes_used.append(dict(n=len(ids), old_indices=[int(j) for j,_ in key],
                                old_answers=[int(z) for _,z in key],
                                extra_old=int(j), **{k:s[0] for k,s in record["same"].items()}))
    ix = np.flatnonzero(np.any(assess, axis=0))
    result = dict(n=len(new), target_columns=ix.tolist(), allowed_probes=available.tolist(),
                  branches=probes_used, metrics={})
    for label, error in [("change_mse", lambda p: (((p-new) @ assess.T)**2).mean(1)),
                         ("brier", lambda p: ((p[:,ix]-new[:,ix])**2).mean(1))]:
        data = {k: error(v) for k,v in pred.items()}
        result["metrics"][label] = {k:dict(mean=float(v.mean()), gain_vs_extra_old=interval(data["extra_old"]-v),
                                            gain_vs_ordinary=interval(data["ordinary"]-v)) for k,v in data.items()}
    return result


if __name__ == "__main__":
    out = {k: experiment(k) for k in ("risk","time")}
    (HERE / "challenge.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    for k,d in out.items():
        for m,rows in d["metrics"].items():
            print(k,m,{a: round(v["mean"],5) for a,v in rows.items()}, rows["alias"])
