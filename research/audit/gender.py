"""Taste: how much of the personalised adjustment is a gender proxy?"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from zipfile import ZipFile
import numpy as np, pandas as pd
from brain.data import load, fetch
from brain.model import fit
from brain.design import probes
from brain.evaluate import selected, method, mse
from brain.select import configuration
pm = lambda y, p: float(np.nanmean(mse(y, p)))
P = load("taste"); prior = P.semantics().prior.to_numpy()
with ZipFile(fetch("taste.zip")) as z:
    frame = pd.read_csv(z.open("responses.csv"), encoding="cp1252")
female = (frame.Gender == "female").to_numpy(float); female[frame.Gender.isna().to_numpy()] = np.nan
fitp, test = P.people("fit"), P.people("test"); src, tgt = P.columns("source"), P.columns("test")
Y = P.answers; yt = Y[np.ix_(test, tgt)]
cfg = configuration("taste", False); task = selected(fit(P, tgt, False), cfg)
order = probes(task, cfg["design"], 64)
pp = np.broadcast_to(prior[tgt], yt.shape)
g = female[test]; ok = np.isfinite(g)
for k in (2, 16):
    j = order[:k]; p = task.predict(j, Y[np.ix_(test, src[j])], method(cfg, k))
    delta = p - prior[tgt]
    # share of variance in delta explained by gender, per item, averaged
    r2 = [np.corrcoef(delta[ok, t], g[ok])[0, 1] ** 2 for t in range(len(tgt))]
    # replace each person's delta by the gender-group mean delta (computed on test predictions, no labels)
    gd = delta.copy()
    for v in (0, 1):
        m = ok & (g == v); gd[m] = delta[m].mean(0)
    gd[~ok] = 0
    print(f"k={k}: selected gain {pm(yt, pp) - pm(yt, p):.4f}; mean R^2(delta ~ gender) {np.mean(r2):.2f}; "
          f"gain if delta replaced by its gender-group average {pm(yt, pp) - pm(yt, np.clip(prior[tgt] + gd, 1, 5)):.4f}")
# Oracle: gender-specific fit-cohort target means vs pooled
mu = np.nanmean(Y[np.ix_(fitp, tgt)], 0)
gf = female[fitp]
mg = {v: np.nanmean(Y[np.ix_(fitp[gf == v], tgt)], 0) for v in (0, 1)}
pg = np.where((g == 1)[:, None], mg[1], mg[0]); pg[~ok] = mu
print(f"oracle fit-cohort mean {pm(yt, np.broadcast_to(mu, yt.shape)):.4f}; oracle gender-specific mean {pm(yt, pg):.4f}")
# prior + gender shift learned from fit cohort target labels (oracle)
print(f"prior + oracle gender offset: {pm(yt, np.clip(prior[tgt] + pg - mu, 1, 5)):.4f} (prior {pm(yt, pp):.4f})")
