"""Exploratory decomposition of the original, frozen 48-answer transfer test."""
import json

import numpy as np

from . import experiment as e


def main():
    settings = json.loads((e.HERE / "validation.json").read_text())
    stored = json.loads((e.HERE / "results.json").read_text())
    if stored["config"] != settings["config"]:
        raise ValueError("Re-run the experiment first")
    data = e.load()
    panel = data.subset(slice(0, 31))
    pooled = settings["pooled"]
    prior = e.Prior(data.subset(slice(31, 60)), pooled, settings["selected"][pooled])
    offset = prior.logits(panel)
    ids = np.arange(len(panel.choice))
    w = np.random.default_rng(e.SEED + 1).multinomial(
        len(ids), np.full(len(ids), 1/len(ids)), size=5000)/len(ids)
    result = {}
    for j, scenario in enumerate(e.SCENARIOS):
        order, future = e.history(panel, scenario, e.TEST_REPS, [e.SEED, 9, j])
        unequal = panel.shared[..., 2] != 0
        masks = {"all": future, "unequal": future & unequal, "equal": future & ~unequal}
        scenario_out = {}
        for label, mask in masks.items():
            if not mask.any(axis=1).all():
                raise ValueError("Empty stratum")
            base = e.metrics(e.expit(offset)[None], panel.choice, mask)
            record = {"count": int(mask.sum()), "baseline": base.mean(axis=0).tolist()}
            for method in ("shared", "calibration", "hierarchy", "library"):
                predict = e.personalize(prior, panel, offset, order, method, settings["selected"][method])
                values = e.metrics(predict(ids), panel.choice, mask)
                if label == "all":
                    original = stored["results"][scenario]["48"]["scores"][method]
                    np.testing.assert_allclose(values.mean(axis=0), original)
                gain = base[:, 0] - values[:, 0]
                record[method] = dict(nll_gain=gain.mean(), improved=int((gain > 0).sum()),
                                      interval=np.quantile(w @ gain, [.025, .975]).tolist())
            scenario_out[label] = record
        result[scenario] = scenario_out
    (e.HERE / "diagnostics.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
