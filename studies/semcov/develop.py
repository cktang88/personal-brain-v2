"""Leave-one-dev-block-out development of calibrated semantic covariance. No test data."""
import sys

import numpy as np

from brain import relate
from brain.data import BLOCKS
from studies.simulator.setup import inputs, mse

from .elicit import path

MODEL = sys.argv[1] if len(sys.argv) > 1 else "anthropic/claude-haiku-5.5"


def run(name, noise=0.3, penalty=1.0, verbose=True):
    d = inputs(name, "dev")  # dev people, dev blocks, their frozen 16-question plan
    p = d["panel"]
    r_llm, srcs, tgts, _ = relate.read_links(path(name, MODEL))
    src = p.columns("source")
    col = {k: i for i, k in enumerate(tgts)}
    F = p.people("fit")
    mu_s, sd_s, z_s = relate.standardize(p.answers[np.ix_(F, src)])
    r_ss = relate.correlation(z_s)
    dev_items = p.columns("dev")
    mu_d, sd_d, z_d = relate.standardize(p.answers[np.ix_(F, dev_items)])
    r_sd_true = relate.correlation(z_s, z_d)
    r_sd_llm = r_llm[:, [col[k] for k in p.items.index[dev_items]]]
    prior = p.semantics().prior.to_numpy()
    blocks = p.items.block.to_numpy()[dev_items]
    asked = np.searchsorted(src, d["asked"])
    rows = []
    tcols = {k: i for i, k in enumerate(d["targets"])}
    for b in BLOCKS[name]["dev"]:
        hold = blocks == b
        cal = relate.Calibration.fit(r_sd_llm[:, ~hold], r_sd_true[:, ~hold], prior[src],
                                     prior[dev_items][~hold], sd_d[~hold], penalty)
        t_idx = [tcols[i] for i in dev_items[hold]]
        truth = d["truth"][:, t_idx]
        pr_t = prior[dev_items][hold]

        def cov(r_st, sd_t):
            return relate.Covariance(mu_s, sd_s, r_ss, r_st, pr_t, sd_t, noise)

        c = cov(cal.links(r_sd_llm[:, hold], prior[src], pr_t), cal.spread(pr_t))
        raw = cov(np.nan_to_num(r_sd_llm[:, hold]), cal.spread(pr_t))
        orc = cov(r_sd_true[:, hold], sd_d[hold])
        h = d["history"]
        own = c.plan(16)
        h_own = p.answers[np.ix_(d["people"], src[own])]
        dev = np.nanmean(h - d["means"], 1, keepdims=True)
        preds = {
            "prior": np.broadcast_to(pr_t, truth.shape),
            "shift.4": np.clip(pr_t + .4 * np.nan_to_num(dev), 1, 5),
            "local": d["local"][:, t_idx],
            "llm_raw": raw.predict(asked, h),
            "csc": c.predict(asked, h),
            "csc_ownplan": c.predict(own, h_own),
            "oracle_r": orc.predict(asked, h),
        }
        rows.append({k: mse(truth, v).mean() for k, v in preds.items()})
        rows[-1]["r_llm"] = np.corrcoef(r_sd_llm[:, hold].ravel(), r_sd_true[:, hold].ravel())[0, 1]
        rows[-1]["r_cal"] = np.corrcoef(c.r_st.ravel(), r_sd_true[:, hold].ravel())[0, 1]
        if verbose:
            print(f"{name:5} {b:11} " + " ".join(f"{k} {v:.4f}" for k, v in rows[-1].items()))
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


if __name__ == "__main__":
    for name in ("twin", "taste"):
        m = run(name)
        print(f"{name:5} MEAN        " + " ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
