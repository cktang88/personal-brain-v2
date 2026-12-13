"""Compare regenerated result files with a committed version, numerically.

Re-running an experiment on another machine (different BLAS, NumPy or pandas)
changes the last digits of floating point results, which makes ``git diff``
useless for deciding whether a code change altered a finding. This module
compares JSON, CSV (optionally gzipped) and NPZ files value by value with a
relative tolerance and reports only real differences.

    brain check                 # every tracked result file vs HEAD
    brain check --ref main --rtol 1e-6 results/twin_new.json
"""

from __future__ import annotations

import io
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import ROOT

SUFFIXES = (".json", ".csv", ".csv.gz", ".npz")


@dataclass
class Difference:
    path: str
    where: str
    old: object
    new: object

    def __str__(self) -> str:
        return f"{self.path}:{self.where}: {self.old!r} -> {self.new!r}"


def _close(a, b, rtol: float, atol: float) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return bool(np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True))
    return a == b


def _walk(a, b, where: str, rtol: float, atol: float, out: list[tuple[str, object, object]]):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b), key=str):
            if key not in a or key not in b:
                out.append((f"{where}/{key}", a.get(key, "<missing>"), b.get(key, "<missing>")))
            else:
                _walk(a[key], b[key], f"{where}/{key}", rtol, atol, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((f"{where}[len]", len(a), len(b)))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _walk(x, y, f"{where}[{i}]", rtol, atol, out)
    elif not _close(a, b, rtol, atol):
        out.append((where or "/", a, b))


def _frames(old: pd.DataFrame, new: pd.DataFrame, rtol, atol, out):
    if old.shape != new.shape or list(old.columns) != list(new.columns):
        out.append(("shape", (old.shape, list(old.columns)), (new.shape, list(new.columns))))
        return
    for col in old.columns:
        a, b = old[col], new[col]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            bad = ~np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=rtol, atol=atol,
                              equal_nan=True)
        else:
            bad = (a.astype(str) != b.astype(str)).to_numpy()
        for i in np.flatnonzero(bad)[:5]:
            out.append((f"row {i}, {col}", a.iloc[i], b.iloc[i]))
        if bad.sum() > 5:
            out.append((f"{col}", "...", f"{int(bad.sum())} differing rows"))


def compare_bytes(name: str, old: bytes, new: bytes, rtol=1e-9, atol=1e-12) -> list[Difference]:
    """Differences between two versions of one result file (empty if equivalent)."""
    if old == new:
        return []
    out: list[tuple[str, object, object]] = []
    if name.endswith(".json"):
        _walk(json.loads(old), json.loads(new), "", rtol, atol, out)
    elif name.endswith((".csv", ".csv.gz")):
        kw = {"compression": "gzip"} if name.endswith(".gz") else {}
        _frames(pd.read_csv(io.BytesIO(old), **kw), pd.read_csv(io.BytesIO(new), **kw),
                rtol, atol, out)
    elif name.endswith(".npz"):
        with np.load(io.BytesIO(old)) as a, np.load(io.BytesIO(new)) as b:
            for key in sorted(set(a.files) | set(b.files)):
                if key not in a.files or key not in b.files:
                    out.append((key, key in a.files, key in b.files))
                    continue
                x, y = a[key], b[key]
                if x.shape != y.shape or x.dtype.kind != y.dtype.kind:
                    out.append((key, (x.shape, x.dtype), (y.shape, y.dtype)))
                elif x.dtype.kind in "fc":
                    bad = ~np.isclose(x, y, rtol=rtol, atol=atol, equal_nan=True)
                    if bad.any():
                        out.append((key, f"{int(bad.sum())} values differ",
                                    float(np.abs(x - y)[bad].max())))
                elif not np.array_equal(x, y):
                    out.append((key, "differs", ""))
    else:
        out.append(("bytes", len(old), len(new)))
    return [Difference(name, *row) for row in out]


def _git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def changed(ref: str = "HEAD") -> list[str]:
    """Tracked result files whose bytes differ from ``ref``."""
    names = _git("diff", "--name-only", ref, "--").decode().split()
    return [n for n in names if n.endswith(SUFFIXES) and (ROOT / n).exists()]


def check(paths=None, ref="HEAD", rtol=1e-9, atol=1e-12) -> list[Difference]:
    """Compare working-tree files with ``ref``. Defaults to every changed result file."""
    names = list(paths) if paths else changed(ref)
    found = []
    for name in names:
        rel = str(Path(name).resolve().relative_to(ROOT)) if Path(name).is_absolute() else name
        try:
            old = _git("show", f"{ref}:{rel}")
        except subprocess.CalledProcessError:
            found.append(Difference(rel, "", "<not in " + ref + ">", "<new file>"))
            continue
        found += compare_bytes(rel, old, (ROOT / rel).read_bytes(), rtol, atol)
    return found
