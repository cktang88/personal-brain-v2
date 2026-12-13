"""One fixed random draw of four probes per person, same direct forecast instruction."""
import argparse
import json
import os

import numpy as np
import pandas as pd
from brain.data import load
from brain.evaluate import interval
from brain.narrative import standardize
from .revision import packets
from .correct import inputs
from .correction_packets import remaining
from .run import HERE,centered,match,scores


def run(create=False):
    p=load("twin")
    bank,base,expect,ratings,_,full,target=inputs(p)
    rng = np.random.default_rng(71124)
    path = np.stack([rng.permutation(16)[:4] for _ in range(len(base))])
    observed = ratings[np.arange(len(base))[:,None],path]
    if create:
        for i,packet in enumerate(packets(p,base,path,observed,target)):
            with open(f"/tmp/refinement_{i}.txt","w",opener=lambda f,flags:os.open(f,flags,0o600)) as out:
                out.write(packet)
        return
    def read(name):
        f=pd.concat([pd.read_csv(HERE/f"{name}_{k}.csv",header=None,index_col=0) for k in range(6)])
        assert list(f.index)==[f"r{i:03}" for i in range(len(base))]
        x=f.to_numpy(float)
        assert x.shape==base.shape and np.all((x>=1)&(x<=5))
        return x
    methods=dict(essay=base,full=full,selected=read("revision"),random=read("random"))
    ref=p.people("fit")
    test=p.people("test")[remaining()]
    y=p.answers[np.ix_(test,target)]
    q=standardize(p.answers[np.ix_(np.r_[ref,test],p.columns("source"))],len(ref))
    _,a,b,_=match(q[len(ref):])
    out=scores(methods,y,np.nanmean(p.answers[np.ix_(ref,target)],axis=0),a,b)
    err={k:np.nanmean(centered(y-v)**2,axis=1) for k,v in methods.items()}
    out["gain_of_selected"]={k:interval(v-err["selected"]) for k,v in err.items()}
    (HERE/"randomized.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out["scores"]["random"],out["gain_of_selected"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--packets",action="store_true")
    run(parser.parse_args().packets)
