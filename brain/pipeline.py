"""The ordered list of commands that regenerate every committed result.

Each step is a module run with ``python -m``. Steps earlier in the list produce
inputs for later ones (``brain.select`` writes the configuration that
``brain.evaluate`` and ``brain.neural`` read), so run them in order.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass

from .paths import ROOT


@dataclass(frozen=True)
class Step:
    module: str  # module name, optionally followed by arguments
    summary: str
    core: bool = False


STEPS: tuple[Step, ...] = (
    Step("brain.pilot", "Pilot comparison of predictor families on development data", True),
    Step("brain.select", "Choose interview design, model and penalties on development data", True),
    Step("brain.evaluate", "Score the frozen interview on held-out people and topics", True),
    Step("brain.neural", "Portable 16-answer linear and tanh encoders", True),
    Step("studies.blind.score", "Direct language-model forecasts vs local model"),
    Step("studies.future.score", "Later self-reports from the Twin follow-up wave"),
    Step("studies.encoders.score", "Sentence encoders vs signed annotations"),
    Step("studies.discovery.run", "Dynamic feature discovery from residual patterns"),
    Step("studies.reversals.run", "Who will consistently disagree?"),
    Step("studies.reversals.links", "Language-model relationship estimates"),
    Step("studies.reversals.direct", "Direct comparison on the reversal targets"),
    Step("studies.field.challenge", "Nonlinear and hierarchical alternatives"),
    Step("studies.veto.experiment", "Executable decision hypotheses"),
    Step("studies.psychometrics.generalizability", "Two-wave variance decomposition"),
    Step("studies.psychometrics.measurement", "Graded response theory and adaptive testing"),
    Step("studies.voices.correct", "Learning from personal writing: corrections"),
    Step("studies.voices.revision", "Learning from personal writing: revisions"),
    Step("studies.voices.randomized", "Learning from personal writing: random selection"),
    Step("studies.semcov.run", "Calibrated semantic covariance (frozen language-model links)"),
    Step("studies.semcov.crossval dev", "Semantic covariance: leave-one-block-out development"),
    Step("studies.semcov.crossval test", "Semantic covariance with identity questions: test"),
)

#: Single-threaded BLAS keeps results identical from run to run.
THREADS = {k: "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}


def select(names=(), core_only=False) -> list[Step]:
    """Steps matching any of ``names`` (substring match), in pipeline order."""
    steps = [s for s in STEPS if s.core or not core_only]
    if names:
        steps = [s for s in steps if any(n in s.module for n in names)]
        if not steps:
            raise SystemExit(f"No step matches {', '.join(names)}. See `brain reproduce --list`.")
    return steps


def run(steps, keep_going=False, quiet=False) -> list[tuple[Step, int, float]]:
    """Run steps from the repository root, each in a fresh interpreter."""
    env = {**os.environ, **THREADS}
    done = []
    for i, step in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] {step.module}: {step.summary}", flush=True)
        start = time.monotonic()
        proc = subprocess.run(
            [sys.executable, "-m", *step.module.split()],  # a step may carry arguments
            cwd=ROOT,
            env=env,
            stdout=subprocess.DEVNULL if quiet else None,
        )
        elapsed = time.monotonic() - start
        done.append((step, proc.returncode, elapsed))
        status = "ok" if proc.returncode == 0 else f"failed ({proc.returncode})"
        print(f"      {status} in {elapsed:.0f}s", flush=True)
        if proc.returncode and not keep_going:
            break
    return done
