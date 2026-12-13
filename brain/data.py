"""Real, ordinal response panels. Split by both people and question blocks."""
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("BRAIN_CACHE", ROOT / ".data"))
TWIN = ("https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500/resolve/"
        "f883165a3026fde855dfd448e0cd16443ab257b6/question_catalog_and_human_response_csv/")
FILES = {
    "twin.json": (TWIN + "question_catalog.json",
                  "e72e305f0c7c83bb990e97de4c0cf2c718ead18cc197239b7feeb354c9ac1bef"),
    "twin.csv": (TWIN + "wave1_3_response.csv",
                 "fc227b1682e2654fd4b2a8152294b68118c0e3be4d83f4a9af5f3e96df56d3f0"),
    "taste.zip": ("https://www.kaggle.com/api/v1/datasets/download/miroslavsabo/young-people-survey",
                  "dc556ce84ee9ad4942d2b6d97fdfa8b87b9f464bed74b244b7f8c18cc9c7c348"),
}


def fetch(name, table=FILES):
    url, digest = table[name]
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=120) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Unexpected download for {name}. Check upstream version at {url}.")
        path.write_bytes(payload)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}.")
    return path


# Fixed before evaluating. No target block is also used for elicitation.
BLOCKS = {
    "twin": {
        "source": ["traits", "green", "self_concept", "maximizing"],
        "dev": ["cognition", "empathy", "uniqueness", "closure"],
        "test": ["values", "minimalism", "individualism", "policy"],
    },
    "taste": {
        "source": ["interests", "outlook"],
        "dev": ["music", "fears"],
        "test": ["movies", "spending"],
    }
}
SPLITS = {"twin": (1300, 300, 458), "taste": (610, 150, 250)}
TWIN_BLOCKS = {25: "traits", 26: "cognition", 29: "values", 35: "minimalism",
               232: "empathy", 235: "green", 233: "individualism", 234: "uniqueness",
               237: "self_concept", 238: "closure", 239: "maximizing", 287: "policy"}


@dataclass
class Panel:
    name: str
    items: pd.DataFrame
    answers: np.ndarray

    def columns(self, part):
        return np.flatnonzero(self.items.block.isin(BLOCKS[self.name][part]))

    def people(self, part):
        n, v, t = SPLITS[self.name]
        assert len(self.answers) == n + v + t
        order = np.random.default_rng(7301).permutation(n + v + t)
        return {"fit": order[:n], "dev": order[n:n+v], "test": order[n+v:]}[part]

    def semantics(self):
        path = Path(__file__).with_name(self.name + "_features.csv")
        df = pd.read_csv(path, index_col="item")
        assert df.index.is_unique and set(df.index) == set(self.items.index)
        df = df.loc[self.items.index]
        assert df.prior.between(1, 5).all() and np.isfinite(df.values).all()
        return df


def load(name):
    rows, values = [], []
    if name == "twin":
        catalog = json.loads(fetch("twin.json").read_bytes())
        frame = pd.read_csv(fetch("twin.csv"), low_memory=False)
        assert frame.pid.is_unique
        for q in catalog:
            if q["QuestionType"] != "Matrix":
                continue
            block = TWIN_BLOCKS.get(int(q["QuestionID"][3:]))
            if block is None:
                continue
            for col, text in zip(q["csv_columns"], q["Rows"], strict=True):
                levels = len(q["Columns"])
                assert levels in (5, 9)
                # Preserve half-steps for the nine-point values scale.
                values.append(1 + (frame[col].to_numpy(float) - 1) * 4 / (levels - 1))
                prefix = {"traits": "I see myself as someone who ",
                          "values": "I value ", "policy": "I support "}.get(block, "")
                rows.append((col, block, prefix + text.strip(), levels))
    elif name == "taste":
        with ZipFile(fetch("taste.zip")) as z:
            questions = pd.read_csv(z.open("columns.csv"), encoding="cp1252")
            frame = pd.read_csv(z.open("responses.csv"), encoding="cp1252")
        assert list(questions.short) == list(frame.columns)
        for i, text in enumerate(questions.original, start=1):
            if i in (74, 75, 108, 109, 133) or i > 140:
                continue
            block = next(b for stop, b in [(19, "music"), (31, "movies"), (63, "interests"),
                                          (73, "fears"), (132, "outlook"), (140, "spending")]
                         if i <= stop)
            if i == 2:
                text = "I prefer fast music to slow music."
            elif 3 <= i <= 19:
                text = f"I enjoy {text} music."
            elif 21 <= i <= 31:
                text = f"I enjoy {text}."
            elif block == "interests":
                text = f"I am interested in {text}."
            elif block == "fears":
                text = f"I am afraid of {text}."
            rows.append((f"y{i}", block, text.strip(), 5))
            values.append(frame.iloc[:, i-1].to_numpy(float))
    else:
        raise ValueError(name)
    items = pd.DataFrame(rows, columns=["item", "block", "text", "levels"]).set_index("item")
    y = np.stack(values, axis=1)
    assert items.index.is_unique and np.nanmin(y) >= 1 and np.nanmax(y) <= 5
    return Panel(name, items, y)
