"""Predict later judgments on questions outside the original Twin questionnaire."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from brain.data import ROOT, fetch, load
from brain.design import probes
from brain.encode import vectors
from brain.evaluate import selected
from brain.model import Task, fit
from brain.select import configuration

BASE = ("https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500-Mega-Study/resolve/"
        "0401b715a341ac4b5f98b4424b4aecf9d29570d0/.dat/")
FILES = {"followup.csv": (BASE + "quantitative_intuition/raw_data/response.csv",
                          "154e28c38f2cd1d02d80dfd75178db3d2794307ebebfddea3c801a47b2df705a")}
HERE = Path(__file__).parent


def source():
    """Prepare histories and item metadata only. No future ratings needed."""
    panel = load("twin")
    path = fetch("followup.csv", FILES)
    ids = pd.read_csv(fetch("twin.csv"), usecols=["pid"]).pid.values
    returning = pd.read_csv(path, usecols=["TWIN_ID"], skiprows=[1, 2]).TWIN_ID
    assert returning.is_unique and len(returning) == 1435 and returning.isin(ids).all()
    held = panel.people("test")
    eligible = held[np.isin(ids[held], returning)]
    # Do not reuse people from the original direct LM comparison.
    direct = np.flatnonzero(~np.isin(eligible, held[:96]))[:192]
    assert len(direct) == 192
    with path.open(encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        text = dict(zip(next(reader), next(reader), strict=True))
    items = pd.read_csv(ROOT / "brain/followup_features.csv", index_col="item")
    expected = [f"Q20_{i}" for i in range(1, 21) if i != 9] + [f"Q1_{i}" for i in range(1, 20)]
    assert items.index.tolist() == expected
    items["text"] = [text[i].split(" - ")[-1] for i in items.index]
    items["block"] = ["analytical"] * 19 + ["intuitive"] * 19
    items["levels"] = 5
    cfg = configuration("twin", False)
    # Target-blind design. Optimize questions for development constructs only.
    plan = selected(fit(panel, panel.columns("dev"), False), cfg)
    order = probes(plan, cfg["design"], 64)
    src = panel.columns("source")
    q = panel.items.text.values[src[order[:16]]]
    h = panel.answers[np.ix_(eligible, src)]
    rng = np.random.default_rng(8127)
    t = np.r_[rng.choice(19, 6, replace=False), 19 + rng.choice(19, 6, replace=False)]
    return panel, ids[eligible], direct, q, h, order, items, t


def packets():
    _, _, direct, q, h, order, items, t = source()
    header = """Predict later survey ratings for adults in the US. Only use the answers supplied.
Each row begins with a profile key, followed by 16 earlier answers in the input order below.
All inputs and outputs run from 1 (strongly disagree) to 5 (strongly agree).
Give twelve point predictions of expected rating per person. Use one decimal place.
Minimize expected squared error. Consider scale use, strength of evidence, latent values,
the direction of each statement and how uncertain you are. Shrink uncertain inferences.
Respond with CSV, no header, profile key then the twelve numbers. No explanations.
INPUT_ORDER
"""
    for i, text in enumerate(q, 1):
        header += f"{i}. {text}\n"
    header += "OUTPUT_ORDER\n"
    for i, text in enumerate(items.text.values[t], 1):
        header += f"{i}. {text}\n"
    for part in range(4):
        yield header + "PROFILES\n" + "".join(
            f"f{i:03}," + ",".join(str(int(x)) for x in h[direct[i], order[:16]]) + "\n"
            for i in range(part * 48, (part + 1) * 48))


if __name__ == "__main__":
    for i, packet in enumerate(packets()):
        Path(f"/tmp/future{i}.txt").write_text(packet)
