"""Language-model persona simulator vs the selected local model, held to the audit's benchmark.

Phase 1 (dev people, dev blocks): choose the blend weight between the simulator and the
local model. Phase 2 (test people, test blocks, the frozen 16-question interview): score
every method once. Target answers are used only for scoring.

    python -m studies.simulator.run --model anthropic/claude-sonnet-5.5 [--runs 1] [--dev 100]

Responses are cached in .responses/, so re-running is free. Forecasts are archived in
studies/simulator/forecasts_<panel>.csv.gz and scores in studies/simulator/results.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from brain import llm
from brain.evaluate import centered, interval
from brain.model import fit
from brain.select import configuration

from .setup import inputs, mse

HERE = Path(__file__).parent
WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 2)


def forecasts(model, d, runs, temperature):
    """Average of ``runs`` simulator passes (run 0 is deterministic)."""
    passes = []
    for r in range(runs):
        t = temperature if r else 0.0
        passes.append(llm.simulate(model, d["questions"], d["history"], d["target_items"],
                                   d["prior"], temperature=t, seed=r))
    return np.mean(passes, axis=0), passes


def shift(d, beta):
    """Audit baseline (e): prior + beta * the person's mean deviation on asked questions."""
    dev = np.nanmean(d["history"] - d["means"], axis=1, keepdims=True)
    return np.clip(d["prior"] + beta * np.nan_to_num(dev), 1, 5)


def within(truth, pred, groups):
    """Error after removing each person's level within each topic block."""
    return np.nanmean(centered(truth - pred, groups) ** 2, axis=1)


def two_way(truth, a, b, draws=2000, seed=5):
    """Bootstrap of mean MSE(a) - MSE(b), resampling people AND target items."""
    rng = np.random.default_rng(seed)
    n, m = truth.shape
    ea, eb = (truth - a) ** 2, (truth - b) ** 2
    out = []
    for _ in range(draws):
        i, j = rng.integers(0, n, n), rng.integers(0, m, m)
        out.append(np.nanmean(np.nanmean(ea[np.ix_(i, j)], 1)) - np.nanmean(np.nanmean(eb[np.ix_(i, j)], 1)))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {"low": float(lo), "high": float(hi)}


def two_question(name, d):
    """Audit baseline (g): the selected local model with only the first 2 questions."""
    from brain.design import probes
    from brain.evaluate import method, selected

    p, cfg = d["panel"], configuration(name, False)
    task = selected(fit(p, d["targets"], False), cfg)
    order = probes(task, cfg["design"], 64)[:2]
    h = p.answers[np.ix_(d["people"], p.columns("source")[order])]
    return task.predict(order, h, method(cfg, 2))


def style(name, d):
    """Audit baseline (f): the repo's scale-use-only predictor on the same 16 answers."""
    from brain.design import probes
    from brain.evaluate import selected

    p, cfg = d["panel"], configuration(name, False)
    task = selected(fit(p, d["targets"], False), cfg)
    order = probes(task, cfg["design"], 64)[:16]
    return task.predict(order, d["history"], "style")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="anthropic/claude-sonnet-5.5")
    ap.add_argument("--runs", type=int, default=1, help="simulator passes averaged per person")
    ap.add_argument("--temperature", type=float, default=0.7, help="for passes after the first")
    ap.add_argument("--dev", type=int, default=100, help="dev people per panel for the blend")
    ap.add_argument("--panels", default="twin,taste")
    args = ap.parse_args()

    report = {"model": args.model, "runs": args.runs, "panels": {}}
    for name in args.panels.split(","):
        # ---- phase 1: dev people, dev blocks
        dv = inputs(name, "dev", people=args.dev)
        sim_dev, _ = forecasts(args.model, dv, args.runs, args.temperature)
        blend = [mse(dv["truth"], w * sim_dev + (1 - w) * dv["local"]).mean() for w in WEIGHTS]
        w = float(WEIGHTS[int(np.argmin(blend))])
        betas = np.round(np.arange(0, 1.51, 0.05), 2)
        beta = float(betas[int(np.argmin([mse(dv["truth"], shift(dv, b)).mean() for b in betas]))])

        # ---- phase 2: frozen test evaluation
        d = inputs(name, "test")
        sim, passes = forecasts(args.model, d, args.runs, args.temperature)
        t, g = d["truth"], d["groups"]
        preds = {
            "prior": np.broadcast_to(d["prior"], t.shape),
            "prior_plus_shift": shift(d, beta),
            "style": style(name, d),
            "selected_2q": two_question(name, d),
            "selected": d["local"],
            "simulator": sim,
            "blend": w * sim + (1 - w) * d["local"],
        }
        scores = {}
        for key, p in preds.items():
            e, s = mse(t, p), mse(t, d["local"])
            scores[key] = {
                "mse": float(e.mean()),
                "within": float(within(t, p, g).mean()),
                "gain_vs_selected": interval(s - e),
                "gain_vs_selected_two_way": two_way(t, d["local"], p),
                "share_better_than_selected": float(np.mean(e < s - 1e-9)),
                "share_worse_than_selected": float(np.mean(e > s + 1e-9)),
            }
        if args.runs > 1:
            per_run = [float(mse(t, p).mean()) for p in passes]
            scores["simulator"]["run_mse"] = per_run
        report["panels"][name] = {
            "people": len(t), "targets": t.shape[1], "blend_weight": w, "shift_beta": beta,
            "dev_people": len(dv["truth"]), "dev_blend_curve": dict(zip(map(str, WEIGHTS), blend)),
            "scores": scores,
        }
        np.savetxt(HERE / f"forecasts_{name}.csv.gz", sim, fmt="%.3f", delimiter=",")
        print(name, {k: round(v["mse"], 4) for k, v in scores.items()}, flush=True)
    report["usage"] = {"new_calls": llm.USAGE.calls, "cached": llm.USAGE.cached,
                       "cost_usd": round(llm.USAGE.cost, 4)}
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["usage"])


if __name__ == "__main__":
    main()
