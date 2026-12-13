"""Competing models of how a choice changes with its consequences."""
from itertools import product

import numpy as np

from brain.rules import Rules

# Rows common to all three scales. Lottery sure amount minus expected value.
RISK = np.array([-2.5,-2.,-1.75,-1.5,-1.25,-1.,-.75,-.5,-.25,0.,.25,.5,1.,2.])
# Extra payment for waiting. Exclude two rows with no extra compensation.
TIME = np.array([3.,2.,1.5,1.,.75,.5,.25])


def programs(domain):
    rows, names = [], []
    def add(name, criterion, grid, greater):
        # criterion has shape (three stakes, two conditions)
        margin = np.asarray(criterion)[..., None] - grid
        rows.append((margin >= 0 if greater else margin < 0).ravel())
        names.append(name)

    steps = np.array([6., 8., 10.])
    if domain == "risk":
        # General premium models. The spread grows from 6 to 10 only at test.
        for pos, neg, exponent in product(np.arange(-2.75, 2.51, .25),
                                          np.arange(-2.75, 2.51, .25), (0, 1, 2)):
            spread = np.array([1., 1., 10/6])[:, None]
            add(f"certainty premium gain {pos:g}, loss {neg:g}, spread exponent {exponent}",
                spread**exponent * np.array([pos, neg]), RISK, True)
        # Power certainty equivalents allow a change when the worse outcome
        # moves away from zero even if the spread stays fixed.
        for a, b in product((.25,.5,.75,1.,1.25,1.5,2.,3.,5.), repeat=2):
            low = np.array([0.,2.,0.])
            ce = lambda power: ((steps**power + low**power) / 2)**(1/power) - (steps+low)/2
            add(f"power utility gain {a:g}, loss {b:g}", np.c_[ce(a), -ce(b)], RISK, True)
    elif domain == "time":
        # Waiting one week vs two, payment today vs both in the future.
        for delay, now, wealth, duration in product(
                (0.,.25,.5,.75,1.,1.5,2.,3.,4.), (0.,.25,.5,.75,1.,1.5,2.,3.,4.),
                (0, 1), (0., .5, 1.)):
            factor = (steps/8.)**wealth * np.array([1.,1.,2.])**duration
            add(f"waiting cost later {delay:g}, today {now:g}, amount exponent {wealth}, time exponent {duration:g}",
                factor[:, None]*np.array([delay, now]), TIME, False)
        for rate, beta in product((.005,.02,.05,.1,.2,.4,.8), (.5,.7,.8,.9,.95,1.)):
            ratio = (1+rate)**(-np.array([1.,1.,2.]))
            add(f"quasi-hyperbolic weekly rate {rate:g}, present factor {beta:g}",
                steps[:,None]*(1-ratio[:,None]*[1.,beta]), TIME, False)
    else:
        raise ValueError(domain)
    tab = np.stack(rows).astype(int)
    cut = tab.shape[1]*2//3
    return Rules(tab[:, :cut], tab[:, cut:], names)
