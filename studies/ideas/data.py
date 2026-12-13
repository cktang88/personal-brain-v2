"""Resolve idea indices from the source survey. Return matched rows, never public IDs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from brain.data import load,fetch
from studies.future.panel import BASE
from studies.voices.encode import embed, fingerprint

HERE = Path(__file__).resolve().parent
FILES = {
    "idea.qsf":(BASE+"idea_evaluation/raw_data/survey.qsf",
                "13eea7da5f240513862c2a860e33267a34dacd80022660bd6df09833773763c7"),
    "idea_evaluation.csv":(BASE+"idea_evaluation/raw_data/response.csv",
                           "ab8444271270a69b5605f7e54ad76c0d1d04842f8e7518c4f38aafdaef147395")
}


def stimuli():
    elements = json.loads(fetch("idea.qsf",FILES).read_bytes())["SurveyElements"]
    blocks = next(e["Payload"] for e in elements if e["Element"]=="BL")
    survey = {e["PrimaryAttribute"]:e["Payload"] for e in elements if e["Element"]=="SQ"}
    bank, tags = {}, {}
    for entry in blocks:
        if not entry["Description"].startswith("idea evaluation - "):
            continue
        source,disclosure = [s.split()[0] for s in entry["Description"].split(" - ")[1:]]
        q = survey[entry["BlockElements"][0]["QuestionID"]]
        assert "How creative" in q["QuestionText"] and "Field/3" in q["QuestionText"]
        assert q["ChoiceOrder"]==[1,2,3,4,5]
        tags[source,disclosure] = q["DataExportTag"]
        loop = entry["Options"]["LoopingOptions"]
        assert loop["Randomization"]=="Subset" and int(loop["TotalRandSubset"])==20
        texts = [loop["Static"][str(i)]["3"] for i in range(1,201)]
        assert bank.setdefault(source,texts)==texts
    ordered = np.asarray(bank["human"]+bank["AI"],str)
    assert len(set(x.strip().lower() for x in ordered))==400 and len(tags)==6
    return ordered,tags


def vectors(rebuild=False):
    text,_ = stimuli()
    path = HERE/"ideas.npz"
    if rebuild:
        np.savez_compressed(path,vectors=embed(text).astype("f"),digest=fingerprint(text))
    with np.load(path) as f:
        assert f["digest"].item()==fingerprint(text)
        return f["vectors"].astype(float)


def panel():
    text,tags = stimuli()
    frame = pd.read_csv(fetch("idea_evaluation.csv",FILES),skiprows=[1,2],low_memory=False)
    ids = pd.Index(pd.read_csv(fetch("twin.csv"),usecols=["pid"]).pid)
    assert frame.TWIN_ID.is_unique and frame.TWIN_ID.isin(ids).all() and len(frame)==1174
    index = ids.get_indexer(frame.TWIN_ID)
    p = load("twin")
    splits = [np.flatnonzero(np.isin(index,p.people(k))) for k in ("fit","dev","test")]
    raw = p.answers[index][:,p.columns("source")]
    y = np.full((len(index),400),np.nan)
    arm = np.full(len(index),-1)
    for (source,disclosure),tag in tags.items():
        keys = [str(i)+"_"+tag for i in range(1,201)]
        x = frame[keys].to_numpy(float)
        group = (frame.source.eq(source)&frame.condition.eq(disclosure)).values
        assert np.all(np.isfinite(x).sum(1)==20*group)
        start = 0 if source=="human" else 200
        y[group,start:start+200] = x[group]
        arm[group] = 3*(start//200)+["baseline","partial","full"].index(disclosure)
    assert (arm>=0).all() and np.isin(y[np.isfinite(y)],np.arange(1,6)).all()
    return y,arm,index,raw,splits


if __name__=="__main__":
    print(stimuli()[1],list(map(len,panel()[-1])))
    print(vectors(True).shape)
