"""Leave-one-block-out evaluation over every non-test block, and the same code for the test.

For a held-out block B: interview candidates are the Likert source questions outside B (plus
identity questions if enabled); calibration learns from cross-block pairs among the other
non-test blocks; people are the development cohort. For the test, B is the set of test blocks,
calibration uses all non-test blocks and people are the test cohort. Target answers are used
only for scoring.
"""

from pathlib import Path

import numpy as np

from brain import identity, relate
from brain.data import BLOCKS, load
from brain.design import probes
from brain.evaluate import method, selected
from brain.model import fit
from brain.select import configuration

HERE = Path(__file__).parent
TAG = "claude-haiku-5.5"


class Links:
    """Wording-only language-model correlation estimates, assembled for any item pair."""

    def __init__(self, panel):
        p = panel
        self.index = {k: i for i, k in enumerate(p.items.index)}
        n = len(p.items)
        src = p.columns("source")
        self.L = np.full((n, n), np.nan)  # Likert source x item
        self.I = np.full((len(identity.DESCRIPTIONS[p.name]), n), np.nan)  # identity x item
        a, _, targets, _ = relate.read_links(HERE / f"links_{p.name}_{TAG}.json")
        c, *_ = relate.read_links(HERE / f"links_{p.name}_{TAG}_t07s1.json")
        self._put(self.L, src, (a + c) / 2, targets)
        r, _, t, _ = relate.read_links(HERE / f"sources_{p.name}_{TAG}.json")
        self._put(self.L, src, r, t)
        r, _, t, _ = relate.read_links(HERE / f"identity_{p.name}_{TAG}.json")
        self._put(self.I, None, r, t)
        r, _, t, _ = relate.read_links(HERE / f"identity_sources_{p.name}_{TAG}.json")
        self._put(self.I, None, r, t)

    def _put(self, M, rows, r, targets):
        cols = [self.index[k] for k in targets]
        if rows is None:
            M[:, cols] = r
        else:
            M[np.ix_(rows, cols)] = r


class Model:
    """Calibrated semantic covariance on a given interview pool."""

    def __init__(self, panel, links, pool, use_identity, noise, penalty=0.1):
        self.p, self.links, self.pool = panel, links, np.asarray(pool)
        self.use_identity, self.noise, self.penalty = use_identity, noise, penalty
        self.cfg = configuration(panel.name, False)
        self.prior = panel.semantics().prior.to_numpy()
        F = panel.people("fit")
        self.ident = identity.table(panel.name).to_numpy()
        cols = panel.answers[np.ix_(F, self.pool)]
        if use_identity:
            cols = np.c_[cols, self.ident[F]]
        self.mu, self.sd, self.z = relate.standardize(cols)
        self.r_pp = relate.correlation(self.z)
        self.k = len(self.pool)
        self.blocks = panel.items.block.to_numpy()

    def _proxy(self, targets):
        task = selected(fit(self.p, targets, False, source=self.pool), self.cfg)
        return relate.correlation(self.z[:, : self.k], task.y / task.y.std(0).clip(1e-9))

    def calibrate(self, train):
        F = self.p.people("fit")
        _, sd, zt = relate.standardize(self.p.answers[np.ix_(F, train)])
        true = relate.correlation(self.z, zt)
        llm = np.nan_to_num(self.links.L[np.ix_(self.pool, train)])
        proxy = self._proxy(train)
        cross = self.blocks[self.pool][:, None] != self.blocks[train][None, :]
        X = np.stack([llm[cross], proxy[cross]], 1)
        X1 = np.c_[np.ones(len(X)), X]
        self.w = np.linalg.solve(X1.T @ X1 + self.penalty * np.diag([0, 1, 1]),
                                 X1.T @ true[: self.k][cross])
        if self.use_identity:
            x = np.nan_to_num(self.links.I[:, train]).ravel()
            Xi = np.c_[np.ones(len(x)), x]
            self.wid = np.linalg.solve(Xi.T @ Xi + self.penalty * np.diag([0, 1]),
                                       Xi.T @ true[self.k:].ravel())
        self.sdw = np.polyfit(np.abs(self.prior[train] - 3), sd, 2)
        return self

    def covariance(self, targets):
        llm = np.nan_to_num(self.links.L[np.ix_(self.pool, targets)])
        r = self.w[0] + self.w[1] * llm + self.w[2] * self._proxy(targets)
        if self.use_identity:
            r = np.r_[r, self.wid[0] + self.wid[1] * np.nan_to_num(self.links.I[:, targets])]
        pr = self.prior[targets]
        sd_t = np.polyval(self.sdw, np.abs(pr - 3)).clip(0.3, 2)
        return relate.Covariance(self.mu, self.sd, self.r_pp, np.clip(r, -0.9, 0.9), pr, sd_t,
                                 self.noise)

    def responses(self, people):
        a = self.p.answers[np.ix_(people, self.pool)]
        return np.c_[a, self.ident[people]] if self.use_identity else a


def local_model(panel, pool, targets, people, budget):
    """The selected local model rebuilt on this pool: its own question order and forecasts."""
    cfg = configuration(panel.name, False)
    task = selected(fit(panel, targets, False, source=pool), cfg)
    order = probes(task, cfg["design"], 64)[:budget]
    h = panel.answers[np.ix_(people, pool[order])]
    return order, task.predict(order, h, method(cfg, budget))


def evaluate(panel, links, targets, train, pool, people, budgets=(4, 8, 16), noise=0.3):
    """Forecasts of every method at each budget. Truth is not an input."""
    out = {}
    likert = Model(panel, links, pool, False, noise).calibrate(train)
    both = Model(panel, links, pool, True, noise).calibrate(train)
    c_l, c_b = likert.covariance(targets), both.covariance(targets)
    a_l, a_b = likert.responses(people), both.responses(people)
    for k in budgets:
        order, loc = local_model(panel, pool, targets, people, k)
        own_l, own_b = c_l.plan(k), c_b.plan(k)
        out[k] = {
            "local": loc,
            "semcov_local_order": c_l.predict(order, a_l[:, order]),
            "semcov_plan": c_l.predict(own_l, a_l[:, own_l]),
            "semcov_identity_plan": c_b.predict(own_b, a_b[:, own_b]),
            "identity_chosen": [int(j - both.k) for j in own_b if j >= both.k],
        }
    return out


METHODS = ("local", "semcov_local_order", "semcov_plan", "semcov_identity_plan")
# Chosen by leave-one-block-out on non-test blocks (crossval_dev.json): the identity-aware
# planner had the lowest mean error at every budget on both panels.
CHOSEN = "semcov_identity_plan"


def development(name, noise=0.3):
    """Leave each non-test block out in turn; dev people only."""
    from studies.simulator.setup import mse

    p = load(name)
    links, ids = Links(p), list(identity.DESCRIPTIONS[name])
    blocks, src, D = p.items.block.to_numpy(), p.columns("source"), p.people("dev")
    nontest = np.flatnonzero(~np.isin(blocks, BLOCKS[name]["test"]))
    out = {}
    for b in BLOCKS[name]["source"] + BLOCKS[name]["dev"]:
        tg = np.flatnonzero(blocks == b)
        pool = src[blocks[src] != b]
        train = np.setdiff1d(nontest[blocks[nontest] != b], pool)
        res = evaluate(p, links, tg, train, pool, D, noise=noise)
        truth = p.answers[np.ix_(D, tg)]
        out[b] = {str(k): {**{m: float(mse(truth, r[m]).mean()) for m in METHODS},
                           "identity_chosen": [ids[j] for j in r["identity_chosen"]]}
                  for k, r in res.items()}
        print(name, b, {k: round(v[CHOSEN], 4) for k, v in out[b].items()}, flush=True)
    out["MEAN"] = {k: {m: float(np.mean([out[b][k][m] for b in out])) for m in METHODS}
                   for k in out[next(iter(out))]}
    return out


def test(name, noise=0.3):
    """One scoring pass: test people, test blocks, calibration on all non-test blocks."""
    from brain.evaluate import centered, interval
    from studies.simulator.run import two_way
    from studies.simulator.setup import mse

    p = load(name)
    links, ids = Links(p), list(identity.DESCRIPTIONS[name])
    blocks, src, T = p.items.block.to_numpy(), p.columns("source"), p.people("test")
    tg = np.flatnonzero(np.isin(blocks, BLOCKS[name]["test"]))
    nontest = np.flatnonzero(~np.isin(blocks, BLOCKS[name]["test"]))
    train = np.setdiff1d(nontest, src)
    res = evaluate(p, links, tg, train, src, T, noise=noise)
    truth = p.answers[np.ix_(T, tg)]
    groups = blocks[tg]
    prior = np.broadcast_to(p.semantics().prior.to_numpy()[tg], truth.shape)

    def within(pred):
        return np.nanmean(centered(truth - pred, groups) ** 2, axis=1)

    report = {"people": len(T), "items": len(tg),
              "prior": {"mse": float(mse(truth, prior).mean()),
                        "within": float(within(prior).mean())}}
    for k, r in res.items():
        e = {m: mse(truth, r[m]) for m in METHODS}
        row = {m: {"mse": float(e[m].mean()), "within": float(within(r[m]).mean())}
               for m in METHODS}
        gain = e["local"] - e[CHOSEN]
        row["gain_vs_local"] = interval(gain)
        row["gain_vs_local_two_way"] = two_way(truth, r["local"], r[CHOSEN])
        row["share_better"] = float((gain > 0).mean())
        row["share_worse"] = float((gain < 0).mean())
        row["identity_chosen"] = [ids[j] for j in r["identity_chosen"]]
        for b in BLOCKS[name]["test"]:
            c = groups == b
            row[f"block_{b}"] = {m: float(mse(truth[:, c], r[m][:, c]).mean()) for m in METHODS}
        report[str(k)] = row
    return report


def main(argv=None):
    import argparse
    import json

    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=("dev", "test"))
    args = a.parse_args(argv)
    run = development if args.stage == "dev" else test
    report = {name: run(name) for name in ("twin", "taste")}
    path = HERE / f"crossval_{args.stage}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1)[:6000])


if __name__ == "__main__":
    main()
