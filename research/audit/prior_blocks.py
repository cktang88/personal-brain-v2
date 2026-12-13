import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd
from brain.data import load, BLOCKS
for name in ("twin", "taste"):
    p = load(name); sem = p.semantics(); fitp = p.people("fit")
    mu = np.nanmean(p.answers[fitp], 0)
    allmu = np.nanmean(p.answers, 0)
    df = pd.DataFrame({"block": p.items.block, "prior": sem.prior.values, "mu": mu, "allmu": allmu})
    df["err"] = df.prior - df.mu
    role = {b: r for r, bs in BLOCKS[name].items() for b in bs}
    df["role"] = df.block.map(role)
    g = df.groupby(["role", "block"]).apply(lambda d: pd.Series(dict(n=len(d), corr=np.corrcoef(d.prior, d.mu)[0,1],
        bias=d.err.mean(), rmse=np.sqrt((d.err**2).mean()), mad=d.err.abs().mean(), sd_mu=d.mu.std(),
        frac_within_0p15=(d.err.abs()<.15).mean())))
    print(name); print(g.round(3))
    print("prior decimals:", np.unique(np.round(sem.prior.values*10 % 1, 3)))
    # overall by role
    print(df.groupby("role").apply(lambda d: pd.Series(dict(corr=np.corrcoef(d.prior,d.mu)[0,1], rmse=np.sqrt((d.err**2).mean()), mad=d.err.abs().mean()))).round(3))
