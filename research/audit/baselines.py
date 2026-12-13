"""Baselines and decompositions for the 'new' regime main result."""
import sys, json
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from brain.data import load
from brain.model import fit
from brain.design import probes
from brain.evaluate import selected, method, mse, interval
from brain.select import configuration

def pm(y, p):  # person-first MSE
    return float(np.nanmean(mse(y, p)))

def decompose(y, p):
    """Cell-level: total = item-bias^2 + within-item; also person-level component."""
    m = np.isfinite(y)
    e = np.where(m, y - p, np.nan)
    item_bias = np.nanmean(e, 0)                      # mean error per target over people
    resid = e - item_bias
    pers = np.nanmean(resid, 1, keepdims=True)        # person's mean residual (global level)
    rest = resid - pers
    tot = np.nanmean(e**2)
    return dict(total_cell=float(tot), item_bias2=float(np.nansum(item_bias**2 * m.sum(0)) / m.sum()),
                person_level=float(np.nanmean(np.broadcast_to(pers, e.shape)[m]**2)),
                remainder=float(np.nanmean(rest[m]**2)))

out = {}
for name in ("twin", "taste"):
    panel = load(name)
    fitp, dev, test = panel.people("fit"), panel.people("dev"), panel.people("test")
    src, tgt, dtg = panel.columns("source"), panel.columns("test"), panel.columns("dev")
    sem = panel.semantics()
    prior = sem.prior.to_numpy()
    Y = panel.answers
    yt = Y[np.ix_(test, tgt)]
    cfg = configuration(name, False)
    task = selected(fit(panel, tgt, False), cfg)
    order = probes(task, cfg["design"], 64)
    j = order[:16]
    h = Y[np.ix_(test, src[j])]
    p_sel = task.predict(j, h, method(cfg, 16))
    p_prior = np.broadcast_to(prior[tgt], yt.shape)
    r = {}
    r["prior"] = pm(yt, p_prior)
    r["selected"] = pm(yt, p_sel)
    # (c) global constants
    r["const_3"] = pm(yt, np.full_like(yt, 3.))
    r["const_mean_prior"] = pm(yt, np.full_like(yt, prior[tgt].mean()))
    r["const_fit_source_grandmean"] = pm(yt, np.full_like(yt, np.nanmean(Y[np.ix_(fitp, src)])))
    r["const_oracle_target_grandmean_fitcohort"] = pm(yt, np.full_like(yt, np.nanmean(Y[np.ix_(fitp, tgt)])))
    # (a) true fit-cohort mean (= 'known' prior)
    mu_t = np.nanmean(Y[np.ix_(fitp, tgt)], 0)
    r["oracle_fit_mean"] = pm(yt, np.broadcast_to(mu_t, yt.shape))
    mu_test = np.nanmean(yt, 0)
    r["oracle_test_mean_insample"] = pm(yt, np.broadcast_to(mu_test, yt.shape))
    # prior quality
    def pq(cols):
        mu = np.nanmean(Y[np.ix_(fitp, cols)], 0)
        d = prior[cols] - mu
        return dict(n=len(cols), corr=float(np.corrcoef(prior[cols], mu)[0, 1]), bias=float(d.mean()),
                    rmse=float(np.sqrt((d**2).mean())), sd_true=float(mu.std()), sd_prior=float(prior[cols].std()))
    r["prior_quality"] = {k: pq(c) for k, c in (("source", src), ("dev", dtg), ("test", tgt))}
    # (a') prior recalibrated on SOURCE items only (legit: source answers from fit cohort are allowed)
    mu_s = np.nanmean(Y[np.ix_(fitp, src)], 0)
    b = np.polyfit(prior[src], mu_s, 1)
    r["prior_recal_on_source_coef"] = b.tolist()
    r["prior_recal_on_source"] = pm(yt, np.broadcast_to(np.polyval(b, prior[tgt]).clip(1, 5), yt.shape))
    shift = (mu_s - prior[src]).mean()
    r["prior_plus_source_bias"] = pm(yt, np.broadcast_to((prior[tgt] + shift).clip(1, 5), yt.shape))
    # (b) person mean shift from the same 16 answered source questions
    def shift_pred(base, hist, cols, beta):
        d = np.nanmean(hist - mu_s[cols], 1, keepdims=True)
        d = np.nan_to_num(d)
        return np.clip(base + beta * d, 1, 5)
    # choose beta on DEV people / DEV targets (no test targets); same 16 questions
    hd = Y[np.ix_(dev, src[j])]
    yd = Y[np.ix_(dev, dtg)]
    betas = np.round(np.arange(0, 1.51, .05), 2)
    devs = [pm(yd, shift_pred(prior[dtg], hd, j, bb)) for bb in betas]
    bdev = float(betas[int(np.argmin(devs))])
    r["shift_beta_dev"] = bdev
    for bb in (1.0, bdev):
        r[f"prior+shift(beta={bb})"] = pm(yt, shift_pred(prior[tgt], h, j, bb))
    tests = [pm(yt, shift_pred(prior[tgt], h, j, bb)) for bb in betas]
    r["prior+shift(best beta on test, oracle)"] = (float(min(tests)), float(betas[int(np.argmin(tests))]))
    # shift with random 16 questions (no planning)
    rs = []
    for s in range(16):
        jj = np.random.default_rng(6111 + s).permutation(len(src))[:16]
        rs.append(pm(yt, shift_pred(prior[tgt], Y[np.ix_(test, src[jj])], jj, bdev)))
    r["prior+shift(dev beta, random 16)"] = float(np.mean(rs))
    # shift using ALL source answers (68/87)
    hall = Y[np.ix_(test, src)]
    r["prior+shift(dev beta, all sources)"] = pm(yt, shift_pred(prior[tgt], hall, np.arange(len(src)), bdev))
    # oracle mean + shift
    r["oracle_fit_mean+shift(dev beta)"] = pm(yt, shift_pred(mu_t, h, j, bdev))
    # (d) selected model but with oracle means replacing prior (i.e. delta on top of true mean)
    delta = p_sel - prior[tgt]
    r["oracle_fit_mean+selected_delta"] = pm(yt, np.clip(mu_t + delta, 1, 5))
    # Paired CI selected vs prior+shift(dev beta)
    ps = shift_pred(prior[tgt], h, j, bdev)
    r["gain_selected_vs_shift_CI"] = interval(mse(yt, ps) - mse(yt, p_sel))
    r["gain_prior_vs_shift_CI"] = interval(mse(yt, p_prior) - mse(yt, ps))
    # decompositions (cell-level)
    r["decomp"] = {k: decompose(yt, p) for k, p in (("prior", p_prior), ("selected", p_sel),
                                                     ("shift", ps), ("oracle_mean", np.broadcast_to(mu_t, yt.shape)))}
    # mean adjustment over test people per target
    r["mean_abs_avg_delta_per_target"] = float(np.abs(np.nanmean(delta, 0)).mean())
    r["avg_delta_overall"] = float(np.nanmean(delta))
    out[name] = r
print(json.dumps(out, indent=1))
