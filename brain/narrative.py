"""Predict only the part of a judgment not already explained by an interview.

All kernels and weights are constructed from fitting people plus a query side.
The query side may change size without changing other people's forecasts.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def standardize(x, n):
    z = x - x[:n].mean(axis=0)
    return z / z[:n].std(axis=0).clip(.01)


def normalize(x, n):
    z = x - x[:n].mean(0)
    return z / np.sqrt(np.square(z[:n]).sum(1).mean()).clip(1e-7)


def voices(e, n):
    """Orthonormal change of basis on three roles, followed by fit-only scaling."""
    ideal, ought, actual = e.transpose(1,0,2)
    return [normalize(z,n) for z in (ideal+ought+actual, ideal-ought, 2*actual-ideal-ought)]


def gram(z,n):
    return z @ z[:n].T


def kernels(e,n):
    shared,duty,present = [gram(v,n) for v in voices(e,n)]
    # Distinctive gaps may have a different meaning conditional on the theme.
    # The product is an implicit tensor basis over both semantic directions.
    gaps = .5*(duty+present)
    return {"pooled":shared, "roles":(shared+duty+present)/3,
            "context":(shared+gaps+shared*gaps)/3, "gaps":gaps}


def solve_kernel(k, penalty):
    n = k.shape[1]
    factor = cho_factor(k[:n]+penalty*np.eye(n),check_finite=False)
    return cho_solve(factor,k[n:].T,check_finite=False).T


def leave_one_out(x, n, penalty):
    """Apply to either essays or outcome labels to form out-of-sample innovations."""
    # Let H denote the full ridge hat matrix. Exact leave-one-out residuals
    # are (I-H)y divided by 1-H_ii for a fixed input representation.
    h = x @ np.linalg.solve(x[:n].T @ x[:n]+penalty*np.eye(x.shape[1]),x[:n].T)
    residual = np.eye(n)-h[:n]
    residual /= np.diag(residual).copy()[:,None]
    return residual,h[n:]


def orthogonal(k, residual, h):
    """Use the same cross-fit transform on both sides of the kernel."""
    n = k.shape[1]
    fit = residual @ k[:n] @ residual.T
    query = (k[n:]-h@k[:n]) @ residual.T
    return np.vstack([fit,query])/np.diag(fit).mean().clip(1e-8)


def losses(y,pred,groups):
    error = y-pred
    for key in np.unique(groups):
        j = groups == key
        error[:,j] -= error[:,j].mean(1,keepdims=True)
    return np.square(error).mean(1)


@dataclass
class Weights:
    """A prediction is a linear combination of reference response functions."""
    validation: np.ndarray
    target: np.ndarray

    def apply(self,pseudo,prior):
        return np.clip(prior+self.target@pseudo,1.,5.)


class Search:
    def __init__(self,label,prior,groups,proxy):
        self.truth,self.prior,self.groups,self.proxy = label,prior,groups,proxy
        self.records = {}

    def choose(self,name,k,first=None,transform=None):
        rows = []
        if first is not None:
            rows.append(("off",first))
        for penalty in (.05,.25,1.,4.,16.):
            w = solve_kernel(k,penalty)
            if transform is not None:
                w = w@transform
            if first is not None:
                w = first+w
            rows.append((str(penalty),w))
        errors = [float(losses(self.truth,np.clip(self.prior+w[:len(self.truth)]@self.proxy,1,5),
                                     self.groups).mean()) for _,w in rows]
        best = int(np.argmin(errors))
        label,w = rows[best]
        self.records[name] = dict(selected=label,curve={row[0]:v for row,v in zip(rows,errors)})
        return w


def train(x,e,style,ix,n,search):
    """Rows ordered reference / validation / test. No test labels are accepted."""
    q = normalize(standardize(x,n),n)
    s = normalize(standardize(style,n),n)
    k = kernels(e,n)
    qk = gram(q,n)
    fits = {}
    fits["full"] = search.choose("full",qk)
    fits["short"] = search.choose("short",gram(normalize(q[:,ix],n),n))
    fits["style"] = search.choose("style",gram(s,n))
    for name,value in k.items():
        fits[name] = search.choose(name,value)
    fits["additive"] = search.choose("additive",(qk+k["roles"])/2)
    penalty = float(search.records["full"]["selected"])
    residual,h = leave_one_out(q,n,penalty)
    np.testing.assert_allclose(h,fits["full"],atol=1e-10)
    for name in ("pooled","roles","context"):
        clean = orthogonal(k[name],residual,h)
        fits["plus_"+name] = search.choose("plus_"+name,clean,h,residual)
    m = len(search.truth)
    return {name:Weights(w[:m],w[m:]) for name,w in fits.items()}
