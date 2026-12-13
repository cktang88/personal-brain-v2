"""Reproduce the frozen language-model experiment, recalibrate and score locally."""
from collections import Counter
import json
import numpy as np
from brain.principles import center, regress
from .data import HERE, panel
from .forecasts import DEV, fit, inputs, history
from .packets import pairings, rules
from .metrics import report, one, bootstrap
from .behavioral import transfer


def additional(cases, cards, y, p, w, partners):
    # Exploratory, specified after primary scoring. No selection on test people.
    other = inputs(cases, "batch")
    p["direct_wrong_frozen"] = [center(x)*w["direct"][0]/25 for x in other]
    def learn(name, features, ridge, replacement=None):
        coeff = regress(features[:DEV], y, ridge)
        w[name] = coeff.tolist()
        p[name] = [center(z)@coeff for z in features]
        if replacement is not None:
            p[name+"_swap"] = [center(z)@coeff for z in replacement]
    learn("direct_wrong", [x[:,None]/25 for x in other], [1])
    learn("direct_pool", [np.c_[x/25, z/25] for x,z in zip(p["raw_direct"],other)], [1,1])
    numerics = history(cases)
    # Distinguish style of scoring from agreement with reference quality.
    state = []
    for examples in numerics:
        spread = np.mean([np.std(obs) for _,obs in examples])
        agreement = np.mean([np.mean(center(a.quality)*center(obs))/(25**2) for a,obs in examples])
        state.append([(spread-20)/15, agreement-.4])
    state = np.clip(state,-2,2)
    for name in ("direct","rich"):
        q = [x/25 for x in p["raw_"+name]]
        def interaction(indices,d):
            return [x[:,None]*np.r_[1,state[j,:d]] for x,j in zip(q,indices)]
        for size,suffix in [(1,"_scale"),(2,"_agreement")]:
            learn(name+suffix,interaction(range(len(q)),size),[1]+[6]*size,interaction(partners,size))
    def design(i):
        return np.column_stack([p[k][i]/25 for k in ("raw_direct","raw_rich","raw_quality","style",
                                                       "style_adapt")])
    learn("stack", [design(i) for i in range(len(cases))], [1,1,1,2,2])


def main():
    cases,other = panel()
    partners,_ = pairings(cases)
    y = [c.scores.copy() for c in cases[:DEV]]
    a,p,w = fit(cases,y)
    local,meta = transfer(cases,other,partners)
    p.update(local)
    additional(cases,a,y,p,w,partners)
    targets = [c.scores for c in cases[DEV:]]
    preds = {k:v[DEV:] for k,v in p.items()}
    partner = partners[DEV:]-DEV
    result = report(targets,a[DEV:],preds,partner)
    blocks = np.array([(i,j) for i,j in enumerate(partner) if i<j])
    out = {}
    for main, base in [("direct","direct_wrong"),("direct","direct_wrong_frozen"),
                       ("rich","direct"),("rich","rich_blend"),("style_adapt","style"),
                       ("style_adapt","style_swap"),("stack","rich"),("rich_scale","rich"),
                       ("direct_scale","direct"),("direct_agreement","direct"),
                       ("rich_agreement","rich"),("rich_agreement","rich_agreement_swap")]:
        diff = np.stack([np.subtract(one(t,u),one(t,v))*[-1,1,1]
                         for t,u,v in zip(targets,preds[main],preds[base])])
        out[main+" over "+base] = {key:bootstrap(diff[:,j],blocks)
                                   for j,key in enumerate(["mse_reduction","order_gain","top_gain"])}
    result.update(additional_comparisons=out, weights=w, fit_people=DEV,
                  model_selector="gpt-6.3-astra", local=meta,
                  different_format_pairs=sum(cases[i].group!=cases[j].group
                                             for i,j in enumerate(partners))//2,
                  rule_confidence=dict(Counter(v["confidence"] for v in rules())),
                  formats=dict(Counter(c.group for c in cases[DEV:])))
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for name,m in result["metrics"].items():
        print(f"{name:27}", *[f"{x:.4f}" for x in m.values()])
    print(meta,result["opposed"])
    for k,d in out.items():
        print(k,np.round(d["mse_reduction"],2),np.round(d["order_gain"],4))


if __name__=="__main__":
    main()
