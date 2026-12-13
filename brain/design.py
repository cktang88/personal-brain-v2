"""Plan diagnostic questions. No evaluation person's unasked responses are available."""
import numpy as np


def _plan(xx, xy, budget, prefix=()):
    """Greedy conditional variance reduction, averaged or replicated across folds."""
    xx, xy = xx.copy(), xy.copy()
    order = []
    for step in range(min(budget, xx.shape[1])):
        norms = np.sqrt(xx.diagonal(axis1=1, axis2=2).clip(1e-10))[:, :, None]
        effect = xy / norms
        # With two folds, an effect must point in the same direction to earn credit.
        gain = np.mean(effect[0] * effect[-1], axis=1)
        gain[order] = -np.inf
        j = prefix[step] if step < len(prefix) else int(gain.argmax())
        order.append(j)
        col = xx[:, :, j:j+1] / norms[:, j:j+1]
        xy -= col @ effect[:, j:j+1]
        xx -= col @ col.transpose(0, 2, 1)
    return np.array(order, dtype=int)


def probes(task, strategy, budget, seed=0, prefix=(), weights=None):
    if strategy == "random":
        return np.random.default_rng(seed).permutation(task.p)[:budget]
    if strategy == "semantic":
        # A completely answer-free interview. Only frozen item annotations.
        g = task.gram["anchored"]
        return _plan((g[:task.p, :task.p] + 2 * np.eye(task.p))[None],
                     g[None, :task.p, task.p:], budget, prefix)
    if strategy not in ("greedy", "replicate", "contrast"):
        raise ValueError(strategy)
    x, y = task.x, task.y.copy()
    if strategy == "contrast":
        # Discount shifts in a person's overall use of the response scale.
        y -= .8 * y.mean(1, keepdims=True)
    folds = np.array_split(np.random.default_rng(921).permutation(len(x)), 2)
    if strategy == "greedy":
        folds = [np.arange(len(x))]
    xx, xy = [], []
    for f in folds:
        w = np.ones(len(f)) if weights is None else weights[f]
        w = w[:, None] / w.sum()
        a = (x[f] - (w.T @ x[f])).T * w.T
        xx.append(a @ x[f] + .25 * np.eye(task.p))
        xy.append(a @ y[f])
    return _plan(np.stack(xx), np.stack(xy), budget, prefix)


def branch(task, prefix, history, strategy, end):
    """Group histories by deviation from consensus, then replan the next batch.

    Use only previously revealed values. The split threshold comes from the
    reference population. Each row of 'history' may follow a different branch.
    """
    def distance(x):
        return np.mean(x ** 2 / (task.x[:, prefix].var(0) + .25), axis=1)

    ref = distance(task.x[:, prefix])
    point = np.median(ref)
    side = distance(task.residual(prefix, history)) > point
    plans = []
    for high in (False, True):
        w = np.where((ref > point) == high, 1.0, .25)
        plans.append(probes(task, strategy, end, prefix=prefix, weights=w))
    return np.stack(plans)[side.astype(int)]


def adaptive(task, strategy, history, budget):
    """Plan until next branch. First split after four answers, second after eight."""
    n = history.shape[1]
    order = probes(task, strategy, budget)
    for start in (4, 8):
        if n < start or budget <= start:
            break
        order = branch(task, order[:start], history[:, :start], strategy, budget)[0]
    return order
