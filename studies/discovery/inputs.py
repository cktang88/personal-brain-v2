"""Prepare blinded hypothesis prompts from training data only."""
from pathlib import Path
import numpy as np

from brain.data import load
from brain.design import probes
from brain.discovery import residual_modes
from brain.evaluate import selected
from brain.model import center, fit
from brain.neural import encode_items
from brain.select import configuration

HERE = Path(__file__).resolve().parent


def sources(p):
    cfg = configuration(p.name,False)
    plan = selected(fit(p,p.columns("dev"),False),cfg)
    s = p.columns("source")
    j = s[probes(plan,cfg["design"],16)]
    train = p.people("fit")
    rest = np.setdiff1d(s,j)
    mu,x = center(p.answers[np.ix_(train,j)])
    scale = x.std(0).clip(.01)
    _,y = center(p.answers[np.ix_(train,rest)])
    h = encode_items(p.semantics().drop(columns="prior").to_numpy(float))
    return j,rest,mu,scale,x/scale,y,h


def export(p):
    j,s,_,_,x,y,h = sources(p)
    modes,values = residual_modes(h[s],y,x)
    frame = p.items.iloc[s][["text"]].copy()
    frame[[f"axis{i+1}" for i in range(len(values))]] = modes
    frame.to_csv(HERE/f"{p.name}_signals.csv",float_format="%.3f")
    print(p.name,values)
    p.items[["text"]].to_csv(HERE/f"{p.name}_text.csv")


if __name__=="__main__":
    for name in ("twin","taste"):
        export(load(name))
