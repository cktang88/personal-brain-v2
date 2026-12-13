"""Read only the original questionnaire and two choice tasks at both occasions."""
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

CACHE = Path(os.environ.get("BRAIN_CACHE", Path(__file__).resolve().parents[2] / ".data")) / "retest"
BASE = ("https://raw.githubusercontent.com/IanEisenberg/Self_Regulation_Ontology/"
        "4e6e837fb5aaca87ed5914fd9be251156f43eec9/Data/")
HASH = {
    "Complete_subject_x_items.csv": "896e24c89f2b3da607edae61cc99c91897e1fb91d287e89e9eecb2a3609e6ebc",
    "Complete_kirby.csv.gz": "f3e8dd3d1e43af9974caf8bd6621e11cd9d30c9c93c86bb99cf000a163bb0e68",
    "Retest_kirby.csv.gz": "46bae5c1a0f65b63c81a60dc982450078284838c35a44a344dbbeafff244a549",
    "Complete_holt_laury_survey.csv.gz": "f8bedfa6dbc3be00bade83bea6ad2d08a08a13ce75f99cccd9818889e6f29dd7",
    "Retest_holt_laury_survey.csv.gz": "da31a6db67fcb01f8a0363962ed00a5c983182f5118fa625315a838924d9eb64",
}


def read(occasion, filename, **kwargs):
    key = f"{occasion}_{filename}"
    path = CACHE / key
    if not path.exists():
        folder = "" if filename == "subject_x_items.csv" else "Individual_Measures/"
        with urlopen(f"{BASE}{occasion}_02-16-2019/{folder}{filename}", timeout=60) as stream:
            data = stream.read()
        if hashlib.sha256(data).hexdigest() != HASH[key]:
            raise ValueError(f"Unrecognized upstream version of {key}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH[key]:
        raise ValueError(f"Checksum failure for {key}")
    return pd.read_csv(path, **kwargs)


def choices(occasion):
    k = read(occasion, "kirby.csv.gz").query("exp_stage == 'test'")
    h = read(occasion, "holt_laury_survey.csv.gz")
    assert (k.patient1_impatient0 == (k.choice == "larger_later")).all()
    assert (h.safe1_risky0 == (h.response == 1)).all()
    # Match on worker_id. The unnamed row index has a different numbering scheme.
    key = ["reward_size", "small_amount", "large_amount", "later_delay"]
    kirby = k.pivot(index="worker_id", columns=key, values="patient1_impatient0")
    holt = h.pivot(index="worker_id", columns="question_num", values="safe1_risky0")
    assert kirby.index.equals(holt.index) and list(holt.columns) == list(range(2, 12))
    assert kirby.shape[1] == 27 and kirby.notna().all().all()
    return kirby, holt, (min(k.finishtime.min(), h.finishtime.min()),
                         max(k.finishtime.max(), h.finishtime.max()))


def load():
    x = read("Complete", "subject_x_items.csv", index_col="worker").sort_index()
    k, h, dates = choices("Complete")
    future_k, future_h, future_dates = choices("Retest")
    assert dates[1] < future_dates[0] and k.columns.equals(future_k.columns)
    assert x.index.equals(k.index) and x.shape == (522, 593)
    assert not x.columns.str.contains("kirby|holt_laury|patient1|safe1").any()
    train = x.index.difference(future_k.index)
    test = x.index.intersection(future_k.index)
    assert (len(train), len(test), len(future_k)) == (372, 150, 151)
    order = train.append(test)
    small = np.array(k.columns.get_level_values(0) == "small")
    assert small.sum() == 9
    # Log discount rate that makes the two payments equally valuable.
    _, now, later, delay = k.columns.to_frame(index=False).T.to_numpy()
    threshold = np.log(((later / now - 1) / delay).astype(float))
    return (x.loc[order], k.loc[order].to_numpy(), h.loc[order].to_numpy(),
            small, threshold, future_k.loc[test].to_numpy(), future_h.loc[test].to_numpy(),
            len(train), dates, future_dates)
