"""Download and align the Twin-2K-500 response and released simulation files."""

import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import pandas as pd

REVISION = "f883165a3026fde855dfd448e0cd16443ab257b6"
ROOT = f"https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500/resolve/{REVISION}/"
HUMAN = "question_catalog_and_human_response_csv/"
MODELS = {
    "gpt41": "JSON Persona - GPT4.1",
    "mini": "Text Persona - GPT4.1-mini",
    "gemini": "Text Persona - Gemini-Flash2.5",
}
HASHES = {
    "question_catalog.json": "e72e305f0c7c83bb990e97de4c0cf2c718ead18cc197239b7feeb354c9ac1bef",
    "wave1_3_response.csv": "fc227b1682e2654fd4b2a8152294b68118c0e3be4d83f4a9af5f3e96df56d3f0",
    "wave4_response.csv": "09ec1a88bdd48fec95963da3102df0ca467378bf729cbc1c0b869b0f1e4fb942",
    "wave1_3.csv": "9481ceb03edeae4aac3a93079554c1e34b9e8f2ca23bd6e8e98572a14d186887",
    "wave4.csv": "ace9258a2029f36283a61b6066aa8c9d59458fedefaac0afcbbe7797f4a3aaea",
    "gpt41.csv": "c80a3a2c3b8a3e7e96b3f7c7c29eaf3a6f661c6fdd3e0efbee0a71e6e7dc45da",
    "mini.csv": "22937217115db30c064489125e39ceb0539c461b678400d8b3e0827962e5436c",
    "gemini.csv": "4d1940db53710f2aa7a43fa91a500297b3dd0de917953d490c0a140d34b6335e",
}
FIT, DEV, SIZE = 1300, 300, 2058
LEVELS = np.array([5] * 10 + [7] * 8)
GROUPS = {"policy": slice(0, 10), "benefit": slice(10, 14), "risk": slice(14, 18)}
ITEMS = {
    "QID287": "False Cons. self _",
    "QID288": "nonseparabilty bene _",  # spelling in the release
    "QID289": "nonseparability ris _",
}
CACHE = Path(__file__).resolve().parent / ".cache"


def fetch(name):
    path = CACHE / name
    if path.exists():
        data = path.read_bytes()
    else:
        if name.endswith(("_response.csv", ".json")):
            source = HUMAN + name
        else:
            model = MODELS.get(path.stem, MODELS["gpt41"])
            kind = "llm_imputed" if path.stem in MODELS else path.stem
            source = ("LLM_simulation_results/llm_simulations_all_specifications/"
                      f"{model}/csv_comparison/csv_formatted/responses_{kind}_formatted.csv")
        with urlopen(ROOT + quote(source), timeout=90) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected content for {name}")
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        path.write_bytes(data)
    return path


def answers(values):
    """One survival function per ordinal answer, with trailing zeros for shorter scales."""
    assert np.all((values >= 1) & (values <= LEVELS) & (values == np.floor(values)))
    return (values[..., None] > np.arange(1, LEVELS.max())).astype(float)


def panel(test=False, holdout=None, restrict=None):
    first = pd.read_csv(fetch("wave1_3_response.csv")).set_index("pid", verify_integrity=True)
    later = pd.read_csv(fetch("wave4_response.csv")).set_index("pid", verify_integrity=True)
    assert len(first) == SIZE and set(first.index) == set(later.index)
    order = np.random.default_rng(7301).permutation(SIZE)
    if holdout is not None:
        # An exploratory rerun for a limited-coverage simulation release.
        overlap = first.index[order].isin(holdout)
        assert test and overlap.sum() == len(holdout) and (~overlap).sum() >= FIT + DEV
        order = np.r_[order[~overlap][:FIT + DEV], order[overlap]]
    idx = first.index[order if test else order[:FIT + DEV]]
    n_fit = FIT
    if restrict is not None:
        assert test and holdout is None
        keep = idx.isin(restrict)
        n_fit = int(keep[:FIT].sum())
        idx = idx[keep]
    catalog = json.loads(fetch("question_catalog.json").read_text(encoding="utf-8"))
    targets = {q["QuestionID"]: q for q in catalog if q["source"] == "wave4_Q_wave1_3_A"}
    target_names = [c for k in ITEMS for c in targets[k]["csv_columns"]]
    export_names = [prefix + str(j + 1) for k, prefix in ITEMS.items()
                    for j in range(len(targets[k]["csv_columns"]))]

    def exported(name):
        # The second line of these exports contains item text, not a respondent.
        rows = pd.read_csv(fetch(name + ".csv"), skiprows=[1]).set_index(
            "TWIN_ID", verify_integrity=True)
        assert set(rows.index) == set(first.index)
        return rows.loc[idx, export_names].to_numpy(dtype=float)

    # Verify *all* 18 item mappings in both waves and each row join on human data.
    y = later.loc[idx, target_names].to_numpy(dtype=float)
    repeat = first.loc[idx, target_names].to_numpy(dtype=float)
    np.testing.assert_array_equal(exported("wave4"), y)
    np.testing.assert_array_equal(exported("wave1_3"), repeat)
    llms = {name: answers(exported(name)) for name in MODELS}

    # Whitelist earlier non-retest sections using release metadata. No free text.
    prior = [q for q in catalog if q["source"] == "wave1_3_persona_json"]
    features = [q for q in prior if q["BlockName"].strip() == "Demographics" or (
        q["QuestionType"] == "Matrix" and q["Settings"]["Selector"] == "Likert"
        and q["QuestionID"] != "QID125")]  # exclude health symptoms
    cols = [c for q in features for c in q["csv_columns"]]
    assert len(cols) == len(set(cols)) == 243
    assert set(cols).isdisjoint(later.columns)
    frame = first.loc[idx, cols]
    strata = frame[["QID20", "QID22"]].to_numpy()
    parts = {"party": [], "other": [], "values": [], "green": [], "traits": []}
    five = []
    for q in features:
        key = q["QuestionID"]
        x = frame[q["csv_columns"]].to_numpy(dtype=float)
        if q["QuestionType"] == "MC":
            group = "party" if key in {"QID20", "QID22"} else "other"
            parts[group].append((x == np.arange(1, len(q["Options"]) + 1)).astype(float))
        else:
            levels = len(q["Columns"])
            if levels == 5:
                five.append(x)
            group = {"QID29": "values", "QID235": "green"}.get(key, "traits")
            x = np.where(np.isnan(x), np.nanmean(x[:n_fit], axis=0), x)
            x = (x - 1) / (levels - 1)
            if group == "values":
                x = x - x.mean(axis=1, keepdims=True)
            parts[group].append(x)
    views = {name: np.hstack(mats) for name, mats in parts.items()}
    scale = np.hstack(five)
    views["style"] = np.stack([(scale == i).mean(axis=1) for i in range(1, 6)], axis=1)
    views.update({k: matrix.reshape(len(idx), -1) for k, matrix in llms.items()})
    return views, answers(y), answers(repeat), llms, strata, idx.to_numpy()


if __name__ == "__main__":
    print({k: v.shape for k, v in panel()[0].items()})
