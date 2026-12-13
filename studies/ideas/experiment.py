"""Learn what differences between ideas evoke differences between raters."""
import json
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.optimize import nnls, linear_sum_assignment
from scipy.spatial.distance import cdist
from brain.evaluate import interval
from studies.voices.encode import representations
from .data import HERE, panel, stimuli, vectors


def split_ideas(v):
    count, cluster = connected_components(v@v.T>.9)
    permutation = np.random.default_rng(3781).permutation(count)
    ids = np.argsort(permutation)[cluster]/count
    return [np.flatnonzero(b) for b in (ids<.5,(ids>=.5)&(ids<.7),ids>=.7)]


def standard(x,ref):
    return (x-x[ref].mean(0))/x[ref].std(0).clip(.001)


def pcs(x,ref,k):
    z = x-x[ref].mean(0)
    _,_,v = np.linalg.svd(z[ref],full_matrices=False)
    return standard(z@v[:k].T,ref)


def encodings(train,raw,text):
    mean = text.mean(1)
    # Orthogonal contrasts in the three role coordinates.
    ideal,ought,actual = text.transpose(1,0,2)
    contrast = np.c_[pcs(ideal-ought,train,8),pcs(actual-(ideal+ought)/2,train,8)]
    pooled = pcs(mean,train,16)
    traits = pcs(standard(raw,train),train,16)
    return dict(traits=traits,pooled=pooled,contrast=contrast,
                roles=np.c_[pooled,contrast],combined=np.c_[traits,pooled,contrast])


def content(allowed,vec):
    cues = pd.read_csv(HERE/"cue.csv",index_col=0)
    assert list(cues.index)==list(range(400))
    assert cues.prior.between(1,5).all() and np.isin(cues.values[:,1:],[0,1,2]).all()
    words = np.log([len(x.split()) for x in stimuli()[0]])
    meta = standard(np.c_[cues.values,words],allowed)
    # Each block has unit average squared norm. The profile learner uses fewer
    # directions than the pooled content fit to limit interaction complexity.
    rich = np.c_[meta/3,standard(vec,allowed)/np.sqrt(vec.shape[1])]
    low = np.c_[meta/3,pcs(vec,allowed,8)/np.sqrt(8)]
    return rich,low,cues.prior.values


@dataclass
class Fit:
    mu:np.ndarray
    cues:np.ndarray
    profiles:dict
    variance:np.ndarray
    offset:float
    interaction:dict
    style_only:np.ndarray


def ridge(x,y,reg):
    return np.linalg.solve(x.T@x + reg*np.eye(x.shape[1]),x.T@y)


def learn(train_scores, train_rows, arm, allowed, vec, raw, text, penalties):
    """Only training people and available ideas are passed as labels."""
    assert train_scores.shape==(len(train_rows),len(allowed))
    rich,low,_ = content(allowed,vec)
    profile = encodings(train_rows,raw,text)
    xs,ys,labels,arm_means = [],[],[],[]
    for scores in train_scores:
        ids = np.flatnonzero(np.isfinite(scores))
        ix = allowed[ids]
        vals = scores[ids]
        xs.append(rich[ix]-rich[ix].mean(0))
        ys.append(vals-vals.mean())
        labels.append(ix)
        arm_means.append(vals.mean())
    coef = ridge(np.vstack(xs),np.concatenate(ys),penalties["content"])
    uncentered = rich@coef
    bias = np.array(arm_means) - np.array([uncentered[i].mean() for i in labels])
    intercept = np.array([bias[arm[train_rows]==k].mean() for k in range(6)])
    mu = intercept[:,None] + uncentered
    # For distinct ideas j,k, the variance of the residual difference is
    # modeled by noise + squared cue contrasts times population variances.
    cue = np.c_[uncentered-uncentered[allowed].mean(),low]
    designs,errors,x,y=[],[],[],[]
    for ix,out in zip(labels,ys):
        r = out - (uncentered[ix]-uncentered[ix].mean())
        a,b = np.triu_indices(len(ix),1)
        designs.append(np.c_[2*np.ones(len(a)), (cue[ix[a]]-cue[ix[b]])**2])
        errors.append((r[a]-r[b])**2)
        x.append(cue[ix]-cue[ix].mean(0))
        y.append(r)
    variances = nnls(np.vstack(designs),np.concatenate(errors))[0]
    variances[0] = max(.05,variances[0])
    offset = max(.01, (bias-intercept[arm[train_rows]]).var() -
                 variances[0]*np.mean([1/len(v) for v in labels]))
    counts = [len(z) for z in x]
    w = {}
    for key,z in profile.items():
        v = np.repeat(z[train_rows],counts,axis=0)
        design = (np.vstack(x)[:,:,None]*v[:,None]).reshape(len(v),-1)
        d = len(v[0])
        reg = penalties[key]*d
        w[key] = ridge(design,np.concatenate(y),reg).reshape(cue.shape[1],d)
    # Follow-up after learning that the multicomponent fit put zero variance
    # on population slope. Fit style in isolation, without cue competition.
    style_only = nnls(np.vstack(designs)[:,:2],np.concatenate(errors))[0]
    style_only[0] = max(.05,style_only[0])
    return Fit(mu,cue,profile,variances,offset,w,style_only)


def forecast(model, rows, support, answers, arm, key, donor=None, structure="full"):
    """Return predicted scores for all items. Only observed ratings enter."""
    z = model.cues
    coef = np.zeros((len(rows),z.shape[1]+1))
    if key in model.interaction:
        who = rows if donor is None else rows[donor]
        coef[:,1:] = model.profiles[key][who]@model.interaction[key].T
    base = model.mu[arm[rows]]
    basis = np.c_[np.ones(len(z)),z]
    variances = np.r_[model.offset,model.variance[1:]]
    noise = model.variance[0]
    if structure=="separate_style":
        variances[2:] = 0
        noise,variances[1] = model.style_only
    if structure=="style":
        variances[2:] = 0
    if structure=="shift":
        variances[1:] = 0
    if structure=="uniform":
        variances[2:] = variances[2:].mean()
    if support.shape[1]:
        hs = basis[support]
        v = hs*variances
        delta = answers - np.take_along_axis(base,support,axis=1) - np.einsum("nkd,nd->nk",hs,coef)
        inv = v @ hs.transpose(0,2,1) + np.eye(support.shape[1])*noise
        coef += np.einsum("nkd,nk->nd",v,np.linalg.solve(inv,delta[:,:,None])[:,:,0])
    return base,coef


def prepare(y,arm,candidates,allowed,target):
    rng = np.random.default_rng(9560)
    rows,prefix = [],[]
    for row in candidates:
        options = allowed[np.isfinite(y[row,allowed])]
        if len(options)>=8 and np.isfinite(y[row,target]).sum()>=2:
            rows.append(row)
            prefix.append(rng.permutation(options)[:8])
    return np.array(rows),np.array(prefix)


def match(arm,answers):
    # Minimum-distance permutation, constrained to the same arm.
    if answers.shape[1]:
        z = np.c_[answers.mean(1),answers.std(1)]
    else:
        z = np.random.default_rng(4120).normal(size=(len(answers),2))
    cost = cdist(z,z)
    cost[arm[:,None]!=arm] = 1e9
    np.fill_diagonal(cost,1e10)
    perm = linear_sum_assignment(cost)[1]
    assert (perm!=np.arange(len(perm))).all() and (arm==arm[perm]).all()
    return perm


def metrics(truth,pred):
    errors = truth-pred
    a,b = np.triu_indices(truth.shape[1],1)
    y = truth[:,a]-truth[:,b]
    d = pred[:,a]-pred[:,b]
    votes = np.where(np.isfinite(y)&(y!=0),.5+.5*np.sign(y*d),0)
    den = (np.isfinite(y)&(y!=0)).sum(1)
    return (np.nanvar(errors,axis=1,ddof=1),np.nanmean(errors**2,axis=1),votes.sum(1),den)


def output(model,keys,rows,arm,support,answers,target,swap=False):
    x = np.c_[np.ones(len(model.cues)),model.cues][target]
    out = {"arm":np.broadcast_to(model.mu[arm[rows]][:,target].mean(1,keepdims=True),
                                 (len(rows),len(target))),
           "content":model.mu[arm[rows]][:,target]}
    perm = match(arm[rows],answers) if swap else None
    for key in keys:
        base,coef = forecast(model,rows,support,answers,arm,key,structure=key)
        out[key] = base[:,target]+coef@x.T
        if swap and key in ("full","combined","roles"):
            out[key+"_wrong"] = base[:,target]+coef[perm]@x.T
            if key!="full":
                # Preserve all the person's own creativity history.
                b,c = forecast(model,rows,support,answers,arm,key,donor=perm)
                out[key+"_wrong_history"] = b[:,target]+c@x.T
    return out


def run():
    y,arm,index,raw,splits = panel()
    ref,dev,test = splits
    vec = vectors()
    text = representations()[index]
    a,b,target = split_ideas(vec)
    keys = ["traits","pooled","contrast","roles","combined"]
    penalties = {k:10. for k in keys}
    penalties["content"]=10.
    d,hist = prepare(y,arm,dev,a,b)
    devtruth = y[np.ix_(d,b)]
    def fit_dev():
        return learn(y[np.ix_(ref,a)],ref,arm,a,vec,raw,text,penalties)
    grid = {}
    for reg in (.3,3.,30.,300.):
        penalties["content"]=reg
        z = fit_dev().mu[arm[d]][:,b]
        grid[reg] = float(np.nanvar(devtruth-z,axis=1,ddof=1).mean())
    penalties["content"]=min(grid,key=grid.get)
    validation = {}
    for reg in (.3,3.,30.,300.,3000.):
        penalties.update(dict.fromkeys(keys,reg))
        model = fit_dev()
        z = output(model,keys,d,arm,hist[:,:4],y[d[:,None],hist[:,:4]],b)
        validation[reg] = {k:float(np.nanvar(devtruth-v,axis=1,ddof=1).mean()) for k,v in z.items()}
    for k in keys:
        penalties[k] = min(validation,key=lambda q:validation[q][k])
    # Freeze before the other people or ideas enter the protocol.
    source = np.r_[a,b]
    rows,support = prepare(y,arm,test,source,target)
    model = learn(y[np.ix_(ref,source)],ref,arm,source,vec,raw,text,penalties)
    truth = y[np.ix_(rows,target)]
    report = dict(fit_people=len(ref),dev_people=len(d),test_people=len(rows),
                  test_ratings=int(np.isfinite(truth).sum()),test_arms=np.bincount(arm[rows]).tolist(),
                  training_ideas=source.tolist(),target_ideas=target.tolist(),
                  dev_ideas=b.tolist(),dev_content=grid,dev_interactions=validation,
                  penalties=penalties,style_components=model.style_only.tolist(),offset_variance=model.offset,components=model.variance.tolist(),
                  budgets={})
    _,_,prior = content(source,vec)
    for k in (0,4,8):
        allowed = support[:,:k]
        out = output(model,["shift","style","separate_style","uniform","full",*keys],rows,arm,allowed,
                     y[rows[:,None],allowed],target,swap=True)
        out["blind_prior"] = np.broadcast_to(prior[target],truth.shape)
        # Measurement-scale scores are unbounded conditional means here, to keep
        # the contrast metric invariant to additive response style.
        scores = {name:metrics(truth,v) for name,v in out.items()}
        table = {}
        for name,(mse,raw,votes,n) in scores.items():
            table[name]=dict(within=float(mse.mean()),rating=float(raw.mean()),
                order=float(votes.sum()/n.sum()),pairs=int(n.sum()),
                source=[float(mse[arm[rows]//3==s].mean()) for s in range(2)])
        differences = {}
        for name,other in [("full","separate_style"),("uniform","separate_style"),
                           ("roles","separate_style"),("style","content"),("full","style"),("full","uniform"),
                           ("full","full_wrong"),("traits","full"),("roles","full"),
                           ("contrast","full"),("roles","pooled"),("roles","roles_wrong_history"),
                           ("combined","traits"),("combined","full"),("combined","style"),
                           ("combined","combined_wrong"),("combined","combined_wrong_history")]:
            differences[name+"_over_"+other] = {
                label:interval(scores[other][j]-scores[name][j])
                for j,label in enumerate(("within","rating"))}
        report["budgets"][k]=dict(scores=table,gains=differences,
                                  range=[float(np.min(list(out.values()))),float(np.max(list(out.values())))])
    return report


if __name__=="__main__":
    result = run()
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["penalties"],result["components"])
    for k,v in result["budgets"].items():
        print(k,{label:round(a["within"],5) for label,a in v["scores"].items()})
        if k==4:
            for name,x in v["gains"].items():
                print(name,[round(z,5) for z in x["within"].values()])
