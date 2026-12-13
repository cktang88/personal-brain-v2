"""Split people first, then time. Selection does not use any target ratings or reviews."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ASPECTS = ["appearance", "aroma", "palate", "taste"]
N_HISTORY = 16
MIN_PRODUCTS = 10
MIN_TEST = 6
MAX_TEST = 32


@dataclass
class Panel:
    cutoff: int
    ref: pd.DataFrame
    history: pd.DataFrame
    swap: pd.DataFrame
    target: pd.DataFrame


def cohort(frame, year):
    def epoch(y):
        return int(pd.Timestamp(f"{y}-01-01", tz="UTC").timestamp())
    cutoff = epoch(year)
    lo = {2010: 60, 2011: 80}[year]
    prior = frame.time < cutoff
    focal = frame.bucket.between(lo, lo + 19)
    ref = frame.loc[prior & (frame.bucket < 40)]
    eligible = frame["item"].isin(ref["item"].value_counts().loc[lambda count: count >= MIN_PRODUCTS].index)
    ref = ref.loc[eligible.loc[ref.index]].copy()
    swaps = frame.loc[prior & eligible & frame.bucket.between(40, 59)]
    matched = swaps.groupby(["item", "overall"]).indices
    history = frame.loc[prior & eligible & focal]
    history = history.loc[pd.MultiIndex.from_frame(history[["item", "overall"]]).isin(matched.keys())]
    history = history.groupby("person").tail(N_HISTORY)
    history = history.loc[history.groupby("person").person.transform("size") == N_HISTORY]
    future = frame.loc[focal & eligible & ~prior & (frame.time < epoch(year + 1))]
    future = future.loc[future.person.isin(history.person)]
    # Ask about styles absent from all 16 elicited labels.
    seen = pd.MultiIndex.from_frame(history[["person", "kind"]])
    future = future.loc[~pd.MultiIndex.from_frame(future[["person", "kind"]]).isin(seen)]
    future = future.groupby("person").head(MAX_TEST)
    future = future.loc[future.groupby("person").person.transform("size") >= MIN_TEST]
    history = history.loc[history.person.isin(future.person)].sort_values(["person", "time"])
    future = future.sort_values(["person", "time"])
    # Among exact product and overall-rating matches, minimize aspect L1.
    # Ties favor more recent reviews. Both texts are available by cutoff.
    dimensions = swaps[ASPECTS].to_numpy()
    positions = []
    for item, rating, *scores in history[["item", "overall", *ASPECTS]].itertuples(index=False, name=None):
        choices = matched[item, rating][::-1]
        positions.append(choices[np.abs(dimensions[choices] - scores).sum(axis=1).argmin()])
    return Panel(cutoff, ref, history, swaps.iloc[positions], future)
