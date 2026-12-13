"""Is the test-block prior suspiciously unbiased? And how much does prior quality drive the headline?"""
import sys, itertools; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
import numpy as np
from brain.data import load, BLOCKS
from brain.model import fit
from brain.design import probes
from brain.evaluate import selected, method, mse
from brain.select import configuration
pm = lambda y, p: float(np.nanmean(mse(y, p)))
rng = np.random.default_rng(0)
for name in ("twin", "taste"):
    p = load(name); sem = p.semantics(); fitp, test = p.people("fit"), p.people("test")
    prior = sem.prior.to_numpy(); mu = np.nanmean(p.answers[fitp], 0); err = prior - mu
    blocks = list(dict.fromkeys(p.items.block))
    bb = {b: err[(p.items.block == b).values].mean() for b in blocks}
    tb = BLOCKS[name]["test"]; obs = np.mean([bb[b] for b in tb])
    combos = list(itertools.combinations(blocks, len(tb)))
    null = np.array([np.mean([bb[b] for b in c]) for c in combos])
    print(name, "block biases", {b: round(v, 3) for b, v in sorted(bb.items(), key=lambda kv: kv[1])})
    print(f"  test-block mean bias {obs:.3f}; P(random {len(tb)} blocks <= obs) = {(null <= obs + 1e-12).mean():.3f} ({len(combos)} combos)")
    print(f"  P(|mean bias| of random block set <= |obs|) = {(np.abs(null) <= abs(obs) + 1e-12).mean():.3f}")
    # Abs error (accuracy) test as well
    ba = {b: np.abs(err[(p.items.block == b).values]).mean() for b in blocks}
    obsa = np.mean([ba[b] for b in tb]); nulla = np.array([np.mean([ba[b] for b in c]) for c in combos])
    print(f"  test-block MAD {obsa:.3f}; P(random block set MAD <= obs) = {(nulla <= obsa + 1e-12).mean():.3f}")
    # Impact on headline
    tgt, src = p.columns("test"), p.columns("source")
    nontest = np.r_[src, p.columns("dev")]
    b_other = err[nontest].mean()
    yt = p.answers[np.ix_(test, tgt)]
    cfg = configuration(name, False)
    task = selected(fit(p, tgt, False), cfg)
    j = probes(task, cfg["design"], 64)[:16]
    psel = task.predict(j, p.answers[np.ix_(test, src[j])], method(cfg, 16))
    delta = psel - prior[tgt]
    for lab, base in (("prior as shipped", prior[tgt]),
                      (f"prior + source/dev avg bias ({b_other:+.3f})", prior[tgt] + b_other),
                      ("true fit mean (oracle)", mu[tgt])):
        print(f"  {lab:40s} prior-only {pm(yt, np.broadcast_to(np.clip(base,1,5), yt.shape)):.4f}  "
              f"selected-delta {pm(yt, np.clip(base + delta, 1, 5)):.4f}")
    # prior with random noise of source-like RMSE around truth (what a typical-quality prior would give)
    rm = np.sqrt((err[nontest]**2).mean())
    sims = [pm(yt, np.broadcast_to(np.clip(mu[tgt] + rng.normal(b_other, np.sqrt(max(rm**2 - b_other**2, 0)), len(tgt)), 1, 5), yt.shape)) for _ in range(200)]
    print(f"  prior with source/dev-like error (bias {b_other:.3f}, rmse {rm:.3f}), 200 sims: prior-only MSE {np.mean(sims):.4f} [{np.percentile(sims,2.5):.4f},{np.percentile(sims,97.5):.4f}]")
    print(f"  constant (mean of priors) {pm(yt, np.full_like(yt, prior[tgt].mean())):.4f}")
