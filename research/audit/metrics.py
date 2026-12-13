"""Metric validity: match test baselines, exact metric, two-way bootstrap, per-target gain vs overlap."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd
from brain.data import load
from brain.model import fit
from brain.design import probes
from brain.evaluate import selected, method, mse, measure, match, interval
from brain.select import configuration
pm = lambda y, p: float(np.nanmean(mse(y, p)))
for name in ("twin", "taste"):
    print("=" * 20, name)
    P = load(name); sem = P.semantics(); prior = sem.prior.to_numpy()
    fitp, dev, test = P.people("fit"), P.people("dev"), P.people("test")
    src, tgt = P.columns("source"), P.columns("test")
    Y = P.answers; yt = Y[np.ix_(test, tgt)]
    items = P.items.iloc[tgt]; groups, levels = items.block.values, items.levels.values
    cfg = configuration(name, False)
    task = selected(fit(P, tgt, False), cfg)
    j = probes(task, cfg["design"], 64)[:16]
    h = Y[np.ix_(test, src[j])]
    mu_s = np.nanmean(Y[np.ix_(fitp, src)], 0)
    preds = {"selected": task.predict(j, h, method(cfg, 16)),
             "style": task.predict(j, h, "style"),
             "transfer_signed": task.predict(j, h, "transfer:signed")}
    d = np.nan_to_num(np.nanmean(h - mu_s[j], 1, keepdims=True))
    preds["prior+0.4*shift"] = np.clip(prior[tgt] + .4 * d, 1, 5)
    # acquiescence x item-position: people who answer extreme push predictions away from 3
    sd = np.nanstd(h, 1, keepdims=True); sd0 = np.nanstd(Y[np.ix_(fitp, src[j])], 1).mean()
    preds["prior+extremity*(prior-3)"] = np.clip(prior[tgt] + .4 * d + .3 * (sd - sd0) * (prior[tgt] - 3), 1, 5)
    # random noise pattern with zero information
    rng = np.random.default_rng(1)
    preds["noise"] = np.clip(prior[tgt] + rng.normal(0, .2, yt.shape), 1, 5)
    # direct oracle-like: correlation-based single best source item (uses fit cohort target labels => known regime)
    for k, p in preds.items():
        m = match(h, yt, p, groups)
        mm = measure(yt, p, groups, levels)
        print(f"{k:28s} mse {mm['mse'].mean():.4f} within {mm['within'].mean():.4f} exact {mm['exact'].mean():.4f} "
              f"pattern {m['pattern_assignment']['mean']:.3f} [{m['pattern_assignment']['low']:.3f},{m['pattern_assignment']['high']:.3f}]")
    # exact-rating baselines
    mu_t = np.nanmean(Y[np.ix_(fitp, tgt)], 0)
    def mode(col, lv):
        v = Y[fitp, col]; v = v[np.isfinite(v)]; u, c = np.unique(v, return_counts=True); return u[c.argmax()]
    modes = np.array([mode(c, l) for c, l in zip(tgt, levels)])
    for lab, p in (("prior", np.broadcast_to(prior[tgt], yt.shape)),
                   ("oracle fit-cohort mean", np.broadcast_to(mu_t, yt.shape)),
                   ("oracle fit-cohort MODE (target labels)", np.broadcast_to(modes, yt.shape)),
                   ("constant 4", np.full_like(yt, 4.)), ("prior+0.4*shift", preds["prior+0.4*shift"])):
        mm = measure(yt, p, groups, levels)
        print(f"  exact {lab:40s} {mm['exact'].mean():.4f}  mse {mm['mse'].mean():.4f}")
    # 9-point check: grid of y for 9-level items
    if (levels == 9).any():
        g = (yt[:, levels == 9] - 1) * 2
        print("  9-level grid values integer?", np.allclose(g[np.isfinite(g)], np.round(g[np.isfinite(g)])),
              "exact rate prior on 9-pt items", np.nanmean(measure(yt, np.broadcast_to(prior[tgt], yt.shape), groups, levels)["exact"] * 0 + 0) )
        e9 = np.where(np.isfinite(yt[:, levels == 9]), np.rint((preds["selected"][:, levels == 9] - 1) * 2) == (yt[:, levels == 9] - 1) * 2, np.nan)
        e5 = np.where(np.isfinite(yt[:, levels == 5]), np.rint(preds["selected"][:, levels == 5] - 1) == (yt[:, levels == 5] - 1), np.nan)
        print(f"  selected exact on 9-level items {np.nanmean(e9):.3f} vs 5-level items {np.nanmean(e5):.3f}")
    # Two-way bootstrap (people x target items) of gain selected vs prior
    pp = np.broadcast_to(prior[tgt], yt.shape)
    e_prior, e_sel = (yt - pp) ** 2, (yt - preds["selected"]) ** 2
    r = np.random.default_rng(5); gs = []
    for _ in range(2000):
        pi = r.integers(0, len(test), len(test)); ti = r.integers(0, len(tgt), len(tgt))
        a, b = e_prior[np.ix_(pi, ti)], e_sel[np.ix_(pi, ti)]
        gs.append(np.nanmean(np.nanmean(a, 1)) - np.nanmean(np.nanmean(b, 1)))
    print(f"  gain vs prior: people-only CI {interval(mse(yt, pp) - mse(yt, preds['selected']))}")
    print(f"  gain vs prior: people x items two-way bootstrap 95% [{np.percentile(gs, 2.5):.4f}, {np.percentile(gs, 97.5):.4f}]")
    # block-level gains
    for gname in np.unique(groups):
        t = groups == gname
        print(f"   block {gname:14s} n_items {t.sum():2d} gain {pm(yt[:, t], pp[:, t]) - pm(yt[:, t], preds['selected'][:, t]):.4f}")
    # per-target gain vs max |corr| with any single source item in fit cohort (overlap diagnostic)
    Xf = pd.DataFrame(Y[np.ix_(fitp, np.r_[src, tgt])])
    C = Xf.corr().to_numpy()[len(src):, :len(src)]
    maxc = np.nanmax(np.abs(C), 1)
    g_t = np.nanmean(e_prior, 0) - np.nanmean(e_sel, 0)
    order = np.argsort(-g_t)
    tot = g_t.sum()
    print(f"  per-target gain: total(sum over items)={tot:.3f}; top 5 items share {g_t[order[:5]].sum()/tot:.2f}, top 10 {g_t[order[:10]].sum()/tot:.2f}; items with negative gain {np.sum(g_t<0)}/{len(g_t)}")
    print(f"  corr(per-target gain, max|r| with a single source item) = {np.corrcoef(g_t, maxc)[0,1]:.2f}")
    for o in order[:6]:
        sj = np.nanargmax(np.abs(C[o]))
        print(f"    gain {g_t[o]:.3f} max|r| {maxc[o]:.2f}  T: {P.items.text.iloc[tgt[o]][:60]!r}  S: {P.items.text.iloc[src[sj]][:60]!r}")
    # fraction of people made worse
    gp = mse(yt, pp) - mse(yt, preds["selected"])
    print(f"  people helped {np.mean(gp>0):.3f}, hurt {np.mean(gp<0):.3f}, tied {np.mean(gp==0):.3f}")
