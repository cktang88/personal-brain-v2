"""Filesystem locations shared by the package, the studies and the CLI."""

import os
from pathlib import Path

#: Repository root. Studies, research notes and result files live here.
ROOT = Path(__file__).resolve().parents[1]

#: Committed outputs of the main experiment (configurations, scores, weights).
RESULTS = ROOT / "results"

#: Downloaded public survey files. Override with ``BRAIN_CACHE``.
CACHE = Path(os.environ.get("BRAIN_CACHE", ROOT / ".data"))

#: Frozen item annotations and vectors shipped inside the package.
PACKAGE = Path(__file__).resolve().parent


def result(name: str) -> Path:
    """Path of a committed result file, with a helpful error if it is missing."""
    path = RESULTS / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run from a full checkout of the repository "
            "(pip install -e .), or regenerate it with `brain reproduce`."
        )
    return path
