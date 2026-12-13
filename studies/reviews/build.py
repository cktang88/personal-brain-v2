"""Construct the analysis matrices, then materialize labels for evaluation."""
import json
import time

import numpy as np

from .cohort import ASPECTS, cohort
from .data import CACHE, metadata
from .features import build_features


def build():
    frame = metadata()
    # Style and brewery used for future items must already be known at cutoff.
    if (frame.groupby("item")[["kind", "brewery"]].nunique() > 1).any().any():
        raise ValueError("Item metadata varies over time")
    for year in [2010, 2011]:
        start = time.monotonic()
        panel = cohort(frame, year)
        print(f"{year} building features", flush=True)
        base, (real, replacement), coverage = build_features(panel)
        n = panel.target.groupby("person").size().to_numpy()
        gap = np.abs(panel.history[ASPECTS].to_numpy() - panel.swap[ASPECTS].to_numpy()) / 2
        diagnostics = dict(coverage=coverage, people=len(n), targets=int(n.sum()),
                           products=panel.target["item"].nunique(), evidence=len(panel.ref),
                           exact_aspects=float((gap.sum(axis=1) == 0).mean()),
                           aspect_mae=float(gap.mean()))
        np.savez(CACHE / f"panel{year}.npz", base=base.to_numpy(), real=real.to_numpy(),
                 swap=replacement.to_numpy(), labels=panel.target.overall.to_numpy() / 2,
                 counts=n, columns=np.array(real.columns, dtype=str), consensus=base.consensus.to_numpy(),
                 diagnostics=json.dumps(diagnostics))
        print(f"{year} built in {time.monotonic()-start:.1f}s", diagnostics, flush=True)


if __name__ == "__main__":
    build()
