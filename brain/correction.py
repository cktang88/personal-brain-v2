"""A prediction first, then an interview designed to expose its mistakes."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax


class Challenge:
    """Maintain a distribution on reference patterns compatible with the writing.

    Rows of the proxy are hypotheses about *relative* judgment on unseen items.
    They are derived from question features and never treated as human labels.
    """
    def __init__(self, responses, proxy, fidelity=.35):
        if (not 0<fidelity<1 or not np.isin(responses,np.arange(1,6)).all()
            or len(proxy)!=len(responses) or not np.isfinite(proxy).all()):
            raise ValueError("Expected complete 1–5 ratings and matching projections")
        self.mean = responses.mean(0)
        self.scale = responses.std(0).clip(.01)
        self.x = (responses-self.mean)/self.scale
        self.y = proxy-proxy.mean(1,keepdims=True)
        self.y -= self.y.mean(0)
        observed = (responses[:,:,None]==np.arange(1,6)).astype(float)
        background = (observed.sum(0)+.5)/(len(responses)+2.5)
        self.channel = fidelity*observed + (1.-fidelity)*background[None]
        self.features = self.channel.reshape(len(responses),-1)
        # Reuse the same categorical likelihoods for all posterior steps.
        self.moments = (self.features[:,:,None]*self.y[:,None,:]).reshape(len(responses),-1)

    def start(self, expected):
        """Soft maximum entropy matching on the 16 forecast interview answers."""
        if not np.isfinite(expected).all() or np.any((expected<1)|(expected>5)):
            raise ValueError("Forecasts must be finite ratings")
        target = (expected-self.mean)/self.scale
        penalty = .35
        def objective(flat):
            lam = flat.reshape(target.shape)
            u = lam @ self.x.T
            mx = u.max(1,keepdims=True)
            exp = np.exp(u-mx)
            w = exp/exp.sum(1,keepdims=True)
            value = (mx+np.log(exp.mean(1,keepdims=True))).sum()
            value += np.sum(lam*(.5*penalty*lam-target))
            return value,(w@self.x-target+penalty*lam).ravel()
        sol = minimize(objective,np.zeros(target.size),jac=True,method="L-BFGS-B",
                       options={"ftol":1e-13,"gtol":1e-8})
        if not sol.success:
            raise RuntimeError(sol.message)
        return softmax(sol.x.reshape(target.shape)@self.x.T,axis=1)

    def gain(self,w):
        """Expected decrease in variance across all future relative judgments."""
        prob = w @ self.features
        joint = (w@self.moments).reshape(*prob.shape,-1)
        moment = joint - prob[:,:,None]*(w@self.y)[:,None,:]
        return ((moment**2).sum(2)/prob).reshape(len(w),-1,5).sum(2)

    def update(self,w,item,answer):
        if not np.isin(answer,np.arange(1,6)).all():
            raise ValueError("Use one 1–5 answer per person")
        p = self.channel[:,item,answer.astype(int)-1].T
        new = w*p
        return new/new.sum(1,keepdims=True)

    def replay(self,initial,observe,budgets=(4,8,16),order=None):
        """Only observe(indices) can see an interview response. No targets supplied."""
        if max(budgets)>self.x.shape[1]:
            raise ValueError("Insufficient interview items")
        w = initial.copy()
        used = np.zeros((len(w),self.x.shape[1]),bool)
        rows = np.arange(len(w))
        shifts,history,sizes = {},[],{}
        for k in range(1,max(budgets)+1):
            if order is None:
                item = np.where(used,-np.inf,self.gain(w)).argmax(1)
            else:
                item = order[:,k-1]
            if used[rows,item].any():
                raise ValueError("Repeated interview item")
            used[rows,item]=True
            history.append(item)
            w = self.update(w,item,observe(item))
            if k in budgets:
                shifts[k] = (w-initial)@self.y
                sizes[k] = float(np.median(1./np.square(w).sum(1)))
        return shifts,np.stack(history,1),sizes
