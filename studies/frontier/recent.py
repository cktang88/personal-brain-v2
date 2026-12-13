"""Additional open model runs of the same task covering only part of the panel."""

import gzip
import hashlib
import json
import tarfile
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .learn import HUMAN, experiment
from .panel import CACHE, DEV, FIT, ITEMS, answers, panel


def archive(name, path, sha):
    file = CACHE / name
    if file.exists():
        data = file.read_bytes()
    else:
        with urlopen("https://raw.githubusercontent.com/" + path, timeout=120) as res:
            data = res.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch for {file}")
    if not file.exists():
        CACHE.mkdir(exist_ok=True)
        file.write_bytes(data)
    return file


def gemini38():
    file = archive("gemini38.jsonl.gz", "Puneet-Bajaj-IITM/simulated-crowds-eval/"
                   "3c9dfbce7bc82825c721b987a0d07973d072b9db/results/replies/"
                   "gemini-3.8-flash_main.jsonl.gz",
                   "0aff29d7ce0adda2133c0a23cff0bb9e5f7ef1994f4f7fd4e1a5ef5970fdab8e")
    draws = {}
    with gzip.open(file, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["condition"] != "twin":
                continue
            assert row["model"] == "gemini-3.8-flash"
            text = row["reply"]
            reply = json.loads(text[text.index("{"):text.rindex("}") + 1])
            positions = [reply[q]["Answers"]["SelectedByPosition"] for q in ("Q1", "Q19", "Q20")]
            assert [len(v) for v in positions] == [10, 4, 4]
            key = row["pid"], row["sample"]
            assert key not in draws
            draws[key] = answers(np.concatenate(positions))
    ids = sorted({k for k, _ in draws})
    assert len(ids) == 200 and len(draws) == 600
    return {pid: np.mean([draws[pid, j] for j in range(3)], axis=0) for pid in ids}


def sonnet55():
    file = archive("sonnet55.tar.gz", "ChloePark85/twin-deferral/"
                   "667149917fc1960973bd856455ed13988f15bde5/outputs/"
                   "outputs_claude_sonnet_5_5.tar.gz",
                   "5f16131a9a3f4e4ee1b601d6ad867d1dbfb5220b34d7bc36297898d5dc5e2c1b")
    columns = [p + str(j + 1) for p, size in zip(ITEMS.values(), (10, 4, 4)) for j in range(size)]
    draws, ids = [], None
    with tarfile.open(file) as tar:
        for name in ["greedy", "sample_1", "sample_2", "sample_3", "sample_4", "sample_5"]:
            member = (f"claude_sonnet_5_5/full_text_compact2/csv/{name}_ans/"
                      "responses_llm_imputed_formatted.csv")
            table = pd.read_csv(tar.extractfile(member), skiprows=[1])
            df = table.set_index("TWIN_ID", verify_integrity=True).sort_index()[columns]
            if draws:
                assert df.index.equals(ids)
            else:
                ids = df.index
            data = df.to_numpy(dtype=float)
            encoded = answers(np.nan_to_num(data, nan=1))
            encoded[np.isnan(data)] = np.nan
            draws.append(encoded)
    mean = np.nanmean(draws, axis=0)
    assert len(ids) == 300 and np.isfinite(mean).all()
    return dict(zip(ids, mean))


def intersection(name, subset, idx, y, predictions):
    """Refit all models using only the people with available simulations."""
    mask = np.isin(idx, list(subset))
    n_fit, n_dev = int(mask[:FIT].sum()), int(mask[FIT:FIT + DEV].sum())
    test_mask = mask[FIT + DEV:]
    info = {"calibration_fit_n": n_fit, "calibration_dev_n": n_dev}
    views, target, _, _, _, matched = panel(test=True, restrict=list(subset))
    np.testing.assert_array_equal(matched, idx[mask])
    np.testing.assert_array_equal(target, y[mask])
    draws = np.stack([subset[i] for i in matched])
    current = {v: views[v] for v in HUMAN}
    current[name] = draws.reshape(len(draws), -1)
    target[n_fit + n_dev:] = np.nan
    fitted, tuning, _ = experiment(current, target, {name: draws}, n_fit=n_fit, n_dev=n_dev)
    equal = {k: p[n_dev:] for k, p in fitted.items()}
    comparisons = {k: p[test_mask] for k, p in predictions.items()}
    comparisons[name] = equal[name]
    comparisons[name + "_calibrated"] = equal[name + "_calibrated"]
    info["tuning"] = {k: v["best"] for k, v in tuning.items()}
    return comparisons, test_mask, info, equal
