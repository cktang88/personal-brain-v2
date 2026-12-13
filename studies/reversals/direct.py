"""An internal direct-model test on people omitted from the previous two packets."""
import os
from pathlib import Path
import json

import numpy as np
import pandas as pd

from brain.data import load, fetch
from brain.evaluate import interval,mse
from brain.rank_design import coverage
from studies.future.panel import source
from .run import HERE, Replay, Repeated
from .links import assignment, estimates, transfer


def cohort():
    p,ids,subset,*_ = source()
    keys = pd.read_csv(fetch("twin.csv"),usecols=["pid"]).pid.to_numpy()
    test = p.people("test")
    ix = np.flatnonzero(~np.isin(keys[test],ids[subset]) & (np.arange(len(test))>=96))
    assert len(ix)==170
    return ix


def packets():
    p = load("twin")
    m = Replay(p)
    j = coverage(m.reference,16)
    q = p.items.text.iloc[m.source[j]]
    t = p.items.text.loc[p.items.block=="policy"]
    w = pd.read_csv(HERE/"work.csv",index_col="item").text
    header = """Forecast survey responses for adults in the US. Each profile starts with a code
and then sixteen earlier ratings, from 1 (strongly disagree) to 5 (strongly agree).
Predict the expected rating for each of twenty other questions, using only this
profile. Use the 1 to 5 scale with one decimal. Outputs 1-10 measure policy
support (1 strongly oppose, 5 strongly support). Outputs 11-20 measure self-description
(1 definitely untrue of me to 5 definitely true of me, rescaled from a seven-point
question). Minimize expected squared error. Pay attention to individual deviations
in how people would rank the items, uncertainty, scale use and direction of statements.
Output CSV with no header, code then twenty predictions in order, no explanation.
INPUTS
"""
    for marker,seq in [("",q),("OUTPUTS\n",pd.concat([t,w]))]:
        header += marker+"".join(f"{i+1}. {s}\n" for i,s in enumerate(seq))
    x = m.history[cohort()][:,j]
    for part in np.array_split(np.arange(len(x)),4):
        yield header+"PROFILES\n"+"".join(
            f"z{i:03},"+",".join(map(str,x[i].astype(int)))+"\n" for i in part)


def save_packets():
    for n,data in enumerate(packets()):
        path = Path(f"/tmp/ordering_{n}.txt")
        with open(path,"w", opener=lambda file,flags:os.open(file,flags,0o600)) as f:
            f.write(data)





def evaluate():
    p = load("twin")
    m = Replay(p)
    j = coverage(m.reference,16)
    inputs = p.items.index[m.source[j]]
    ix = cohort()
    df = pd.concat([pd.read_csv(HERE/f"forecast_{i}.csv",index_col=0,header=None) for i in range(4)])
    assert list(df.index)==[f"z{i:03}" for i in range(len(ix))]
    direct = df.to_numpy(float)
    assert direct.shape==(len(ix),20) and ((direct>=1.)&(direct<=5.)).all()
    results = {}
    losses = {}
    for label in ("links","work"):
        if label=="links":
            rep = Repeated(p)
            features = p.semantics().loc[p.items.block=="policy"]
            y = p.answers[np.ix_(p.people("test")[ix],m.t[rep.cols])]
            stable = rep.stable[ix]
            yhat = direct[:,:10]
        else:
            features = pd.read_csv(HERE/"work_features.csv",index_col="item")
            raw = pd.read_csv(fetch("twin.csv"),usecols=list(features.index))[features.index].to_numpy(float)
            y = 1.+(raw[p.people("test")[ix]]-1.)*4/6
            a,b = np.triu_indices(y.shape[1],1)
            stable = np.nan_to_num(np.sign(y[:,a]-y[:,b]))
            yhat = direct[:,10:]
        links = estimates(label,inputs,features.index)
        pred = transfer(p,m,j,features,links)
        methods = {"direct_LM":yhat,"prior":pred["prior"][ix],"fixed":pred["fixed"][ix],
                   "raw_links":pred["direct"][ix],"conditioned":pred["conditioned"][ix],
                   "conditioned_rounded":np.round(pred["conditioned"][ix],1)}
        # Post-hoc decomposition using the whole unlabeled forecast batch.
        # Use one constant offset per item to preserve cross-person ordering.
        offset = (yhat-methods["conditioned"]).mean(0)
        adjusted = methods["conditioned"] + offset
        methods.update(recentered=np.clip(adjusted,1.,5.),
                       blended=np.clip((adjusted+yhat)*.5,1.,5.),
                       simple_blend=(methods["conditioned"]+yhat)*.5,
                       direct_mean=np.broadcast_to(yhat.mean(0),yhat.shape))
        # The direct forecasts are quantized. Check whether an apparent gain
        # survives common rounding and a different person's deviation.
        methods.update(blended_rounded=np.round(methods["blended"],1),
                       blended_rotated=np.clip((np.roll(adjusted,1,axis=0)+yhat)*.5,1.,5.),
                       blended_fixed=np.clip(.5*(yhat+methods["fixed"]+
                                           (yhat-methods["fixed"]).mean(0)),1.,5.))
        loss = {k:mse(y,z) for k,z in methods.items()}
        losses[label] = loss
        a,b = np.triu_indices(y.shape[1],1)
        scores = {k:assignment(stable,z[:,a]-z[:,b]) for k,z in methods.items()}
        results[label] = {k:dict(mse=float(v.mean()),assignment=float(scores[k].mean()),
            gain_over_direct_mse=interval(loss["direct_LM"]-v),
            gain_over_direct_assignment=interval(scores[k]-scores["direct_LM"]),
            gain_of_blend_assignment=interval(scores["blended"]-scores[k]))
            for k,v in loss.items()}
    results["pooled"] = {}
    for k in losses["work"]:
        x = (losses["work"][k]+losses["links"][k])/2
        baseline = (losses["work"]["direct_LM"]+losses["links"]["direct_LM"])/2
        results["pooled"][k] = dict(mse=float(x.mean()),gain_over_direct_mse=interval(baseline-x))
    (HERE/"direct.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    for k,v in results.items():
        print(k,v["direct_LM"],v["conditioned"],v["conditioned_rounded"])


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets",action="store_true",help="Write de-identified survey histories locally")
    if parser.parse_args().packets:
        save_packets()
    else:
        evaluate()
