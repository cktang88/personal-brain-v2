"""Public ordinal survey panels, split by people and by question blocks.

Two panels are supported:

``twin``
    Twin-2K-500 (Hugging Face), matrix questions from twelve questionnaire blocks.
``taste``
    The Young People Survey (Kaggle), interests, outlook, music, fears, movies
    and spending.

Every response is mapped to a 1–5 scale. Downloads are pinned by SHA-256 and
cached under :data:`brain.paths.CACHE` (``.data/`` by default, or ``$BRAIN_CACHE``).
Parsed panels are memoised per process; :func:`load` always returns fresh copies,
so callers may modify what they receive.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .paths import CACHE, PACKAGE, ROOT

__all__ = [
    "BLOCKS",
    "CACHE",
    "FILES",
    "PANELS",
    "ROOT",
    "SPLITS",
    "Panel",
    "fetch",
    "load",
]

TWIN = (
    "https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500/resolve/"
    "f883165a3026fde855dfd448e0cd16443ab257b6/question_catalog_and_human_response_csv/"
)

#: name -> (url, sha256). Other modules pass their own table to :func:`fetch`.
FILES: dict[str, tuple[str, str]] = {
    "twin.json": (
        TWIN + "question_catalog.json",
        "e72e305f0c7c83bb990e97de4c0cf2c718ead18cc197239b7feeb354c9ac1bef",
    ),
    "twin.csv": (
        TWIN + "wave1_3_response.csv",
        "fc227b1682e2654fd4b2a8152294b68118c0e3be4d83f4a9af5f3e96df56d3f0",
    ),
    "taste.zip": (
        "https://www.kaggle.com/api/v1/datasets/download/miroslavsabo/young-people-survey",
        "dc556ce84ee9ad4942d2b6d97fdfa8b87b9f464bed74b244b7f8c18cc9c7c348",
    ),
}

PanelName = Literal["twin", "taste"]
Part = Literal["source", "dev", "test"]
People = Literal["fit", "dev", "test"]
PANELS: tuple[PanelName, ...] = ("twin", "taste")

# Fixed before evaluating. No target block is also used for elicitation.
BLOCKS: dict[str, dict[str, list[str]]] = {
    "twin": {
        "source": ["traits", "green", "self_concept", "maximizing"],
        "dev": ["cognition", "empathy", "uniqueness", "closure"],
        "test": ["values", "minimalism", "individualism", "policy"],
    },
    "taste": {
        "source": ["interests", "outlook"],
        "dev": ["music", "fears"],
        "test": ["movies", "spending"],
    },
}

#: Number of (fitting, development, test) people per panel.
SPLITS: dict[str, tuple[int, int, int]] = {"twin": (1300, 300, 458), "taste": (610, 150, 250)}
SPLIT_SEED = 7301

TWIN_BLOCKS = {
    25: "traits",
    26: "cognition",
    29: "values",
    35: "minimalism",
    232: "empathy",
    235: "green",
    233: "individualism",
    234: "uniqueness",
    237: "self_concept",
    238: "closure",
    239: "maximizing",
    287: "policy",
}
TWIN_PREFIX = {"traits": "I see myself as someone who ", "values": "I value ", "policy": "I support "}

# Young People Survey: last column number of each block, in order.
TASTE_BLOCKS = [
    (19, "music"),
    (31, "movies"),
    (63, "interests"),
    (73, "fears"),
    (132, "outlook"),
    (140, "spending"),
]
TASTE_SKIP = {74, 75, 108, 109, 133}


# --------------------------------------------------------------------------- downloads

_verified: dict[Path, tuple[int, int]] = {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name: str, table: dict[str, tuple[str, str]] = FILES) -> Path:
    """Return the cached path of a pinned public file, downloading it if needed.

    The download is written to a temporary file and only moved into the cache
    after its SHA-256 matches, so an interrupted or altered download never
    leaves a corrupt file behind. Each file is hashed at most once per process
    unless it changes on disk.
    """
    url, digest = table[name]
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urlopen(url, timeout=120) as response:
                payload = response.read()
        except URLError as error:
            raise RuntimeError(
                f"Could not download {name} from {url}: {error}. "
                f"Place the file at {path} manually or check your network."
            ) from error
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Unexpected download for {name}. Check upstream version at {url}.")
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{name}.")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    stat = path.stat()
    key = (stat.st_size, stat.st_mtime_ns)
    if _verified.get(path) != key:
        if _sha256(path) != digest:
            raise ValueError(f"Checksum mismatch for {path}. Delete it to download again.")
        _verified[path] = key
    return path


# --------------------------------------------------------------------------- panels


@cache
def _split(name: str) -> dict[str, np.ndarray]:
    n, v, t = SPLITS[name]
    order = np.random.default_rng(SPLIT_SEED).permutation(n + v + t)
    return {"fit": order[:n], "dev": order[n : n + v], "test": order[n + v :]}


@cache
def _features(name: str) -> pd.DataFrame:
    df = pd.read_csv(PACKAGE / f"{name}_features.csv", index_col="item")
    if not df.index.is_unique:
        raise ValueError(f"Duplicate items in {name}_features.csv")
    return df


@dataclass
class Panel:
    """Responses of every person (rows) to every item (columns), on a 1–5 scale.

    ``items`` is indexed by item id with columns ``block``, ``text`` and
    ``levels`` (the number of options in the original question).
    """

    name: str
    items: pd.DataFrame
    answers: np.ndarray

    def columns(self, part: Part) -> np.ndarray:
        """Indices of the items in the source, development or test blocks."""
        return np.flatnonzero(self.items.block.isin(BLOCKS[self.name][part]))

    def people(self, part: People) -> np.ndarray:
        """Indices of the fitting, development or test participants (fixed seed)."""
        n, v, t = SPLITS[self.name]
        if len(self.answers) != n + v + t:
            raise ValueError(f"Expected {n + v + t} people in {self.name}, got {len(self.answers)}")
        return _split(self.name)[part].copy()

    def semantics(self) -> pd.DataFrame:
        """Wording prior and signed concept annotations, aligned to ``items``.

        Annotations were produced from question text alone. See
        ``research/semantic_features.md`` and ``research/taste_features.md``.
        """
        df = _features(self.name)
        if set(df.index) != set(self.items.index):
            raise ValueError(f"{self.name}_features.csv does not cover the panel's items")
        df = df.loc[self.items.index].copy()
        if not (df.prior.between(1, 5).all() and np.isfinite(df.values).all()):
            raise ValueError(f"Invalid annotation values in {self.name}_features.csv")
        return df


def _twin() -> tuple[list, list]:
    rows, values = [], []
    catalog = json.loads(fetch("twin.json").read_bytes())
    frame = pd.read_csv(fetch("twin.csv"), low_memory=False)
    if not frame.pid.is_unique:
        raise ValueError("Duplicate participant ids in Twin-2K-500")
    for q in catalog:
        if q["QuestionType"] != "Matrix":
            continue
        block = TWIN_BLOCKS.get(int(q["QuestionID"][3:]))
        if block is None:
            continue
        levels = len(q["Columns"])
        if levels not in (5, 9):
            raise ValueError(f"Unexpected scale with {levels} levels in {q['QuestionID']}")
        for col, text in zip(q["csv_columns"], q["Rows"], strict=True):
            # Preserve half-steps for the nine-point values scale.
            values.append(1 + (frame[col].to_numpy(float) - 1) * 4 / (levels - 1))
            rows.append((col, block, TWIN_PREFIX.get(block, "") + text.strip(), levels))
    return rows, values


def _taste_text(i: int, block: str, text: str) -> str:
    if i == 2:
        return "I prefer fast music to slow music."
    if 3 <= i <= 19:
        return f"I enjoy {text} music."
    if 21 <= i <= 31:
        return f"I enjoy {text}."
    if block == "interests":
        return f"I am interested in {text}."
    if block == "fears":
        return f"I am afraid of {text}."
    return text


def _taste() -> tuple[list, list]:
    rows, values = [], []
    with ZipFile(fetch("taste.zip")) as z:
        questions = pd.read_csv(z.open("columns.csv"), encoding="cp1252")
        frame = pd.read_csv(z.open("responses.csv"), encoding="cp1252")
    if list(questions.short) != list(frame.columns):
        raise ValueError("Young People Survey columns do not match their descriptions")
    for i, text in enumerate(questions.original, start=1):
        if i in TASTE_SKIP or i > TASTE_BLOCKS[-1][0]:
            continue
        block = next(b for stop, b in TASTE_BLOCKS if i <= stop)
        rows.append((f"y{i}", block, _taste_text(i, block, text).strip(), 5))
        values.append(frame.iloc[:, i - 1].to_numpy(float))
    return rows, values


@cache
def _read(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    readers = {"twin": _twin, "taste": _taste}
    if name not in readers:
        raise ValueError(f"Unknown panel {name!r}. Choose from {', '.join(PANELS)}.")
    rows, values = readers[name]()
    items = pd.DataFrame(rows, columns=["item", "block", "text", "levels"]).set_index("item")
    y = np.stack(values, axis=1)
    if not items.index.is_unique or np.nanmin(y) < 1 or np.nanmax(y) > 5:
        raise ValueError(f"Malformed {name} panel")
    y.setflags(write=False)
    return items, y


def load(name: PanelName) -> Panel:
    """Download (once), parse (once per process) and return a panel."""
    items, y = _read(name)
    return Panel(name, items.copy(), y.copy())
