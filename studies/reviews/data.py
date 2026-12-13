"""Read SNAP BeerAdvocate into a private local cache. Never export review text or handles."""
from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
SHA256 = "a7a629a259b582956f22c8f868275091b3be9573039b10f6c6f8cfd45f54f2a6"
COLS = "person bucket time item brewery kind appearance aroma palate taste overall offset length".split()


def source():
    CACHE.mkdir(mode=0o700, exist_ok=True)
    path = CACHE / "beeradvocate.txt.gz"
    if not path.exists():
        raise FileNotFoundError("Rebuilding requires an authorized local archive. See studies/reviews/README.md")
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != SHA256:
            raise ValueError("Check source and hash before using this archive.")
    return path


def blocks(f):
    buffer = b""
    while chunk := f.read(2**22):
        *parts, buffer = (buffer + chunk).split(b"\n\n")
        yield from parts
    if buffer.strip():
        yield buffer.strip()


def prepare():
    index = CACHE / "index.npy"
    if index.exists():
        return index
    archive = source()
    print("Building local index", flush=True)
    ratings = np.empty((1_600_000, len(COLS)), np.int32)
    people, kinds = {}, {}
    n = 0
    with gzip.open(archive) as f, (CACHE / "text.bin").open("wb") as text:
        for block in blocks(f):
            rows = block.split(b"\n")
            if len(rows) != 13 or not rows[12].startswith(b"review/text:"):
                raise ValueError(f"record structure changed at record {n}")
            name = rows[11].partition(b": ")[2].strip().lower()
            words = rows[12].partition(b": ")[2].strip()
            if not name or not words:
                continue
            if name not in people:
                bucket = int(hashlib.sha256(b"ba-v1:" + name).hexdigest(), 16) % 100
                people[name] = len(people), bucket
            style = kinds.setdefault(rows[4], len(kinds))
            scores = [round(2 * float(s.partition(b": ")[2])) for s in rows[5:10]]
            ratings[n] = (*people[name], int(rows[10].split()[-1]), int(rows[1].split()[-1]),
                          int(rows[2].split()[-1]), style, *scores, text.tell(), len(words))
            text.write(words)
            n += 1
    with index.with_suffix(".part").open("wb") as f:
        np.save(f, ratings[:n])
    index.with_suffix(".part").replace(index)
    return index


def metadata():
    df = pd.DataFrame(np.load(prepare()), columns=COLS)
    df = df.sort_values("time", kind="stable").drop_duplicates(["person", "item"])
    return df.reset_index(drop=True)


def read_text(rows):
    with (CACHE / "text.bin").open("rb") as f:
        for pos, size in zip(rows.offset, rows.length):
            f.seek(int(pos))
            yield f.read(int(size)).decode("latin-1").lower()


if __name__ == "__main__":
    frame = metadata()
    print(len(frame), frame.person.nunique(), frame.item.nunique())
