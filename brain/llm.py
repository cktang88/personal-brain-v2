"""A language-model persona simulator for survey ratings.

Given one person's interview answers, a language model forecasts that person's
expected rating on unseen statements. Each target arrives with the same
wording prior the local model uses, so the model is asked only for the
*personal* deviation: it gains nothing from remembering population averages
of a public dataset.

Calls go to an OpenAI-compatible chat endpoint (OpenRouter by default, key in
``OPENROUTER_API_KEY``). Every response is cached on disk under
``.responses/`` keyed by model and prompt, so re-running an evaluation is free
and exactly reproducible from the cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .paths import ROOT

ENDPOINT = os.environ.get("BRAIN_LLM_URL", "https://openrouter.ai/api/v1/chat/completions")
RESPONSES = Path(os.environ.get("BRAIN_RESPONSES", ROOT / ".responses"))

# How each block's 1–5 scale reads. Twin values were rescaled from nine points.
SCALES = {
    "values": "1 = not important to me, 5 = extremely important (rescaled from a 9-point scale)",
    "policy": "1 = strongly oppose, 5 = strongly support",
    "music": "1 = don't enjoy at all, 5 = enjoy very much",
    "movies": "1 = don't enjoy at all, 5 = enjoy very much",
    "interests": "1 = not interested, 5 = very interested",
    "fears": "1 = not afraid at all, 5 = very afraid",
    "identity": "numeric code as described",
}
AGREE = "1 = strongly disagree, 5 = strongly agree"

SYSTEM = """You are a careful forecaster of individual survey responses.
You receive one real adult's answers to some survey statements and must predict how THIS person \
rates other statements they have not seen yet.

For every target you are told the average rating across all respondents. Start from that average \
and move toward 1 or 5 only as far as the person's answers justify. Consider: their overall scale \
use (do they agree with most things, use extremes, stay near the middle), the values, traits and \
politics their answers reveal, and how directly those bear on each target. When the evidence is \
weak or indirect, stay close to the average. You are scored by squared error, so give the \
expected value of their rating, not the most likely category.

Reply with a single JSON object mapping each target id to a number between 1 and 5 with two \
decimals, e.g. {"t1": 3.40, "t2": 2.15}. No other text."""


@dataclass
class Usage:
    calls: int = 0
    cached: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, usage: dict, cached: bool):
        with self.lock:
            self.cached += cached
            self.calls += not cached
            if not cached:
                self.prompt_tokens += usage.get("prompt_tokens", 0)
                self.completion_tokens += usage.get("completion_tokens", 0)
                self.cost += float(usage.get("cost", 0.0) or 0.0)


USAGE = Usage()


def _post(payload: dict, retries: int = 6) -> dict:
    key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("BRAIN_LLM_KEY")
    if not key:
        raise RuntimeError("Set OPENROUTER_API_KEY (or BRAIN_LLM_KEY) to call a language model.")
    body = json.dumps(payload).encode()
    for attempt in range(retries):
        req = urllib.request.Request(
            ENDPOINT,
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as response:
                data = json.loads(response.read())
            if "choices" in data:
                return data
            error = data.get("error", data)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            error = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 402, 403):
                raise RuntimeError(f"{exc.code}: {exc.read().decode(errors='replace')}") from exc
        time.sleep(min(60, 2**attempt))
    raise RuntimeError(f"Language model call failed after {retries} attempts: {error}")


def complete(model: str, system: str, user: str, temperature: float = 0.0,
             max_tokens: int = 4000, seed: int = 0) -> str:
    """One chat completion, served from the on-disk cache when available."""
    spec = {"model": model, "system": system, "user": user, "temperature": temperature,
            "max_tokens": max_tokens, "seed": seed}
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    path = RESPONSES / model.replace("/", "_") / f"{digest}.json"
    if path.exists():
        record = json.loads(path.read_text())
        USAGE.add(record.get("usage", {}), cached=True)
        return record["text"]
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "usage": {"include": True},
    }
    data = _post(payload)
    text = data["choices"][0]["message"]["content"] or ""
    usage = data.get("usage", {})
    USAGE.add(usage, cached=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"spec": spec, "text": text, "usage": usage,
                               "model_served": data.get("model")}))
    os.replace(tmp, path)
    return text


def _scale(block: str) -> str:
    return SCALES.get(block, AGREE)


def persona_prompt(questions, answers, targets, priors, means=None, hints=None) -> str:
    """questions/targets: lists of (text, block). answers: ratings (NaN = skipped).

    ``means`` are average answers to the interview questions among reference
    respondents, so deviations stand out. ``hints`` are a statistical model's
    forecasts for the targets, offered as a second opinion.
    """
    head = "THIS PERSON'S ANSWERS" + (" (average respondent in parentheses)" if means is not None
                                      else "")
    lines = [head]
    for i, ((text, block), a) in enumerate(zip(questions, answers, strict=True)):
        shown = "skipped" if not np.isfinite(a) else f"{a:g}"
        avg = f" (average {means[i]:.2f})" if means is not None else ""
        lines.append(f"- {text} [{_scale(block)}] -> {shown}{avg}")
    lines.append("")
    lines.append("TARGETS (average respondent rating in parentheses"
                 + ("; a statistical model's forecast for this person in brackets)" if hints
                    is not None else ")"))
    for i, ((text, block), prior) in enumerate(zip(targets, priors, strict=True), 1):
        hint = f" [model {hints[i - 1]:.2f}]" if hints is not None else ""
        lines.append(f"t{i}: {text} [{_scale(block)}] (average {prior:.2f}){hint}")
    return "\n".join(lines)


_NUMBER = re.compile(r'"?(t\d+)"?\s*:\s*(-?\d+(?:\.\d+)?)')


def parse(text: str, count: int) -> np.ndarray:
    """Read ``{"t1": 3.4, ...}``; missing or unreadable targets become NaN."""
    out = np.full(count, np.nan)
    for key, value in _NUMBER.findall(text):
        j = int(key[1:]) - 1
        if 0 <= j < count:
            out[j] = float(value)
    return np.clip(out, 1.0, 5.0)


def simulate(model: str, questions, histories, targets, priors, means=None, hints=None,
             workers: int = 8, temperature: float = 0.0, seed: int = 0,
             system: str = SYSTEM) -> np.ndarray:
    """Forecast ``targets`` for each row of ``histories``. Unparsed values fall back to prior.

    ``hints``, if given, has one row of statistical forecasts per person.
    """
    priors = np.asarray(priors, float)
    histories = np.asarray(histories, float)

    def one(i):
        prompt = persona_prompt(questions, histories[i], targets, priors, means,
                                None if hints is None else hints[i])
        pred = parse(complete(model, system, prompt, temperature, seed=seed), len(targets))
        return np.where(np.isfinite(pred), pred, priors)

    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(one, range(len(histories)))))
