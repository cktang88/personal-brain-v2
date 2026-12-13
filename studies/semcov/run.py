"""Calibrated semantic covariance vs the selected local model, on the frozen main benchmark.

Development (choose settings, blend weight, baseline beta): dev people on dev blocks, each
dev block predicted with a calibration fitted on the other dev blocks. Test: calibration
fitted on all dev blocks, then one scoring pass on test people and test blocks with the
same 16 planned questions the local model used. Target answers are used only for scoring.

    python -m studies.semcov.run

Inputs: frozen language-model correlation estimates in links_*.json (question wording
only; regenerate with python -m studies.semcov.elicit). No network calls here.
"""

import json
from pathlib import Path

import numpy as np

from brain import relate
from brain.evaluate import interval, method, selected
from brain.design import probes
from brain.model import fit
from brain.select import BUDGETS, configuration
from studies.simulator.run import shift, style, two_question, two_way, within
from studies.simulator.setup import inputs, mse

HERE = Path(__file__).parent
MODEL = "claude-haiku-5.5"
# Chosen on dev blocks only (see develop.py and the README).
CONFIG = {"twin": {"rank": None, "noise": 0.3, "penalty": 0.1},
          "taste": {"rank": 10, "noise": 0.1, "penalty": 0.1}}


def links(name):
    """Average of the deterministic and the sampled elicitation pass."""
    a, srcs, tgts, _ = relate.read_links(HERE / f"links_{name}_{MODEL}.json")
    b, *_ = relate.read_links(HERE / f"links_{name}_{MODEL}_t07s1.json")
    return np.nan_to_num((a + b) / 2), list(tgts)


class Semantic:
    """Fit calibration on (source x fit-items) human correlations, predict any target set."""

    def __init__(self, panel, rank=None, noise=0.3, penalty=0.1):
        self.p, self.rank, self.noise, self.penalty = panel, rank, noise, penalty
        self.src = panel.columns("source")
        F = panel.people("fit")
        self.mu_s, self.sd_s, self.z_s = relate.standardize(panel.answers[np.ix_(F, self.src)])
        self.r_ss = relate.correlation(self.z_s)
        e, v = np.linalg.eigh(self.r_ss)
        self.basis = v[:, ::-1][:, :rank] if rank else None
        self.r_llm, tg = links(panel.name)
        self.col = {k: i for i, k in enumerate(tg)}
        self.prior = panel.semantics().prior.to_numpy()
        self.cfg = configuration(panel.name, False)

    def features(self, targets):
        """Stacked relationship estimates for source x targets: language model, wording proxy."""
        r = self.r_llm[:, [self.col[k] for k in self.p.items.index[targets]]]
        if self.basis is not None:
            r = self.basis @ (self.basis.T @ r)
        task = selected(fit(self.p, targets, False), self.cfg)
        proxy = relate.correlation(self.z_s, task.y / task.y.std(0).clip(1e-9))
        return np.stack([r, proxy], -1)

    def calibrate(self, train):
        """Learn r_true ~ a + b*r_llm + c*r_proxy and SD ~ |prior-3| on non-target items."""
        F = self.p.people("fit")
        _, sd, z = relate.standardize(self.p.answers[np.ix_(F, train)])
        X = self.features(train).reshape(-1, 2)
        y = relate.correlation(self.z_s, z).ravel()
        X1 = np.c_[np.ones(len(X)), X]
        self.w = np.linalg.solve(X1.T @ X1 + self.penalty * np.diag([0, 1, 1]), X1.T @ y)
        self.sdw = np.polyfit(np.abs(self.prior[train] - 3), sd, 2)
        return self

    def covariance(self, targets) -> relate.Covariance:
        r_st = np.clip(self.w[0] + self.features(targets) @ self.w[1:], -0.9, 0.9)
        pr = self.prior[targets]
        sd_t = np.polyval(self.sdw, np.abs(pr - 3)).clip(0.3, 2)
        return relate.Covariance(self.mu_s, self.sd_s, self.r_ss, r_st, pr, sd_t, self.noise)


def dev_predictions(name, d):
    """Leave-one-dev-block-out predictions for every dev target."""
    sem = Semantic(d["panel"], **CONFIG[name])
    blocks = d["panel"].items.block.to_numpy()
    asked = np.searchsorted(sem.src, d["asked"])
    out = np.empty_like(d["truth"])
    for b in np.unique(blocks[d["targets"]]):
        hold = blocks[d["targets"]] == b
        sem.calibrate(d["targets"][~hold])
        out[:, hold] = sem.covariance(d["targets"][hold]).predict(asked, d["history"])
    return out


def main():
    report = {"links_model": MODEL, "config": CONFIG, "panels": {}}
    for name in ("twin", "taste"):
        # ---- development: blend weight and shift beta on dev people x dev blocks
        dv = inputs(name, "dev")
        csc_dev = dev_predictions(name, dv)
        weights = np.round(np.arange(0, 1.01, 0.1), 2)
        curve = [float(mse(dv["truth"], w * csc_dev + (1 - w) * dv["local"]).mean())
                 for w in weights]
        w = float(weights[int(np.argmin(curve))])
        betas = np.round(np.arange(0, 1.51, 0.05), 2)
        beta = float(betas[int(np.argmin([mse(dv["truth"], shift(dv, b)).mean() for b in betas]))])

        # ---- test: calibrate on all dev blocks, score once
        d = inputs(name, "test")
        p = d["panel"]
        sem = Semantic(p, **CONFIG[name]).calibrate(p.columns("dev"))
        cov = sem.covariance(d["targets"])
        asked = np.searchsorted(sem.src, d["asked"])
        csc = cov.predict(asked, d["history"])
        t, g = d["truth"], d["groups"]
        preds = {
            "prior": np.broadcast_to(d["prior"], t.shape),
            "prior_plus_shift": shift(d, beta),
            "style": style(name, d),
            "selected_2q": two_question(name, d),
            "selected": d["local"],
            "semantic_covariance": csc,
            "blend": w * csc + (1 - w) * d["local"],
        }
        scores = {}
        for key, pr in preds.items():
            e, s = mse(t, pr), mse(t, d["local"])
            scores[key] = {
                "mse": float(e.mean()),
                "within": float(within(t, pr, g).mean()),
                "gain_vs_selected": interval(s - e),
                "gain_vs_selected_two_way": two_way(t, d["local"], pr),
                "share_better_than_selected": float(np.mean(e < s - 1e-9)),
                "share_worse_than_selected": float(np.mean(e > s + 1e-9)),
            }
        # ---- sample efficiency: same question prefixes for both methods
        cfg = configuration(name, False)
        task = selected(fit(p, d["targets"], False), cfg)
        order = probes(task, cfg["design"], 64)
        own = cov.plan(64)
        curves = {}
        for k in BUDGETS:
            h = p.answers[np.ix_(d["people"], p.columns("source")[order[:k]])]
            ho = p.answers[np.ix_(d["people"], p.columns("source")[own[:k]])]
            curves[str(k)] = {
                "selected": float(mse(t, task.predict(order[:k], h, method(cfg, k))).mean()),
                "semantic_covariance": float(mse(t, cov.predict(order[:k], h)).mean()),
                "semantic_covariance_own_plan": float(mse(t, cov.predict(own[:k], ho)).mean()),
            }
        r_true = relate.correlation(sem.z_s, relate.standardize(
            p.answers[np.ix_(p.people("fit"), d["targets"])])[2])
        report["panels"][name] = {
            "people": len(t), "targets": t.shape[1], "blend_weight": w, "shift_beta": beta,
            "dev_blend_curve": dict(zip(map(str, weights), curve)),
            "link_accuracy_r": float(np.corrcoef(cov.r_st.ravel(), r_true.ravel())[0, 1]),
            "scores": scores, "budgets": curves,
        }
        print(name, {k: round(v["mse"], 4) for k, v in scores.items()}, flush=True)
        print("   budgets", {k: {m: round(x, 4) for m, x in v.items()} for k, v in curves.items()})
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
