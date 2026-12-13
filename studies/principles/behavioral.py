"""Learn cross-format feature interactions from other people's decisions.

This branch receives text and numerical history, no survey labels, target
feedback, model ID, order, or estimates by a language model.
"""
import re
import numpy as np
from .data import normalize, scrub
from brain.principles import center, regress

PATTERNS = (
    r'\b(?:cannot|unable|can.t|sorry|apologi\w+|as an ai)\b',
    r'\b(?:i|my|me|mine|we|us|our)\b', r'\b(?:you|your|yours)\b',
    r'\b(?:however|depends?|consider|both|important|balance)\b',
    r'\b(?:because|since|example|instance|such as)\b',
    r'\b(?:always|never|only|must|absolutely|definitely)\b',
    r'\b(?:maybe|likely|might|may|could|sometimes|possibly)\b',
    r'\b(?:should|please|suggest|recommend|need to|try)\b',
    r'[?!]', r'\d+', r'(?:\n|^)(?:[-*]|\d+[.)])\s', r'[*#`]|http\w*',
)


def features(prompt, replies):
    topic = set(normalize(prompt).split())
    rows = []
    for a in replies:
        words = normalize(a).split()
        types = set(words)
        k, n = len(words), len(a)
        overlap = len(types & topic)
        length = np.log1p(k)
        rows.append([length, (length-4)**2, np.sqrt(k), n/(k+2),
                     len(types)/(1+k), overlap/(1+len(topic)), overlap/(1+len(types)),
                     *[np.log1p(len(re.findall(p,a.lower()))) for p in PATTERNS]])
    return np.asarray(rows)


def transfer(cases, other, partners):
    blocked = {normalize(c.prompt) for c in cases}
    design = [features(c.prompt, c.replies) for c in other]
    scale = np.vstack([center(z) for z in design]).std(0).clip(.03)
    x = [np.clip(center(z)/scale, -4, 4) for z in design]
    y = [c.scores for c in other]
    prior = regress(x, y, [20]*len(scale))
    def build(c, z):
        grad = np.zeros(len(scale))
        energy = np.zeros_like(grad)
        for p, items in c.history[-2:]:
            if normalize(p) in blocked:
                continue
            h = np.clip(center(features(scrub(p), [scrub(r["content"]) for r in items]))/scale, -4,4)
            residual = center([r["score"] for r in items])-center(h)@prior
            grad += center(h).T@residual / len(items)
            energy += (center(h)**2).mean(0)
        return z, grad / (25*(1+energy))

    def matrix(z, g):
        return (z[:,:,None]*g[None,None,:]).reshape(len(z),-1)
    # Predict future residuals only from previous ones. Multiple prior conversations
    # per reference participant are allowed. Held users never influence these weights.
    fit_x, fit_y = [], []
    for c,z in zip(other,x):
        if len(c.history) >= 2:
            z,g = build(c,z)
            fit_x.append(matrix(z,g))
            fit_y.append(center(c.scores)-center(z)@prior)
    link = regress(fit_x, fit_y, np.full(len(scale)**2, 300))
    test = [build(c, np.clip(center(features(c.prompt, c.replies))/scale,-4,4)) for c in cases]
    out = dict(style=[], style_adapt=[], style_swap=[])
    for (z,g),j in zip(test,partners):
        base = center(z)@prior
        out["style"].append(base)
        out["style_adapt"].append(base + center(matrix(z,g))@link)
        out["style_swap"].append(base + center(matrix(z,test[j][1]))@link)
    return out, dict(reference_chats=len(other), transitions=len(fit_x), features=len(scale))
