"""From the checkout run python -m studies.retest.experiment."""
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .models import BUDGETS, blend, fit_empirical, fixed_subsets, hyperbolic, tune
from .panel import load

ROOT = Path(__file__).parent


def predict(x, k, h, small, rate, n):
    """Forecast before touching any follow-up outcomes.

    The first n rows are reference people. Sample queries can access only the
    original small-reward choices of subsequent rows, never their target choices.
    """
    survey = x.to_numpy()
    group = x.T.groupby(x.columns.str.split('.').str[0]).mean().T.to_numpy()
    style = np.column_stack([np.nanmean(survey, 1), np.nanstd(survey, 1)])
    history = k[:, small]
    predictions, settings = {}, {}
    for name, label, other in [('patience', k[:, ~small], h), ('safety', h, k)]:
        y = label[:n]
        candidates = {
            key: tune(feature, y) for key, feature in {
                'scale_use': style, 'survey_means': group, 'survey': survey,
                'other_task': other,
            }.items()
        }
        p = {'population': np.broadcast_to(np.nanmean(y, axis=0), label[n:].shape)}
        p.update({key: fit[0] for key, fit in candidates.items()})
        other_blend, w = blend(candidates['other_task'], candidates['survey'], y)
        p['other_plus_survey'] = other_blend
        cfg = {key: fit[2] for key, fit in candidates.items()}
        cfg['other_plus_survey_weight'] = w
        if name == 'patience':
            count = tune(history.sum(1, keepdims=True), y)
            pattern = tune(history, y)
            p.update(count=count[0], pattern=pattern[0])
            p['pattern_plus_survey'], cfg['pattern_plus_survey_weight'] = blend(
                pattern, candidates['survey'], y)
            cfg.update(count=count[2], pattern=pattern[2])
        predictions[name] = p
        settings[name] = cfg

    original, query = history[:n], history[n:]
    target = k[:n, ~small]
    prior, error, risk = fit_empirical(original, target)
    fixed = prior.ask(original, fixed=True)[1][0]
    alternate = hyperbolic(original, rate, small)
    adaptive, order = prior.ask(query)
    policies = {
        'adaptive': adaptive, 'fixed': prior.ask(query, fixed)[0],
        'hyperbolic': alternate.ask(query)[0],
        'hyperbolic_matched': alternate.ask(query, order)[0],
    }
    random, policies['best_fixed_cv'], subsets = fixed_subsets(original, target, query, error)
    settings['elicitation'] = {
        'best_fixed_cv_subsets': subsets, 'mismatch': error, 'cv_brier': risk, 'fixed_order': fixed.tolist(),
        'small_log_thresholds': rate[small].tolist(),
        'distinct_paths': {str(b): len(np.unique(order[:, :b], axis=0)) for b in BUDGETS},
    }
    return predictions, settings, policies, random


def losses(y, p):
    assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all() and p.shape == y.shape
    return np.column_stack([
        np.nanmean((p-y)**2, axis=1),
        np.nanmean(np.where(np.isfinite(y), (p >= .5) == y, np.nan), axis=1)
    ])


def summary(metrics):
    return dict(zip(('brier', 'accuracy'), metrics.mean(0).tolist()))


def compare(first, second, boot):
    """Positive is better for the first named model, per-person paired comparison."""
    diff = second[:, 0] - first[:, 0]
    if np.max(np.abs(diff)) < 1e-12:
        diff[:] = 0
    acc_diff = first[:, 1] - second[:, 1]
    return {'brier_gain': float(diff.mean()), 'ci95': np.quantile(
        diff[boot].mean(1), [.025, .975]).tolist(),
        'accuracy_gain': float(acc_diff.mean()), 'accuracy_ci95': np.quantile(
        acc_diff[boot].mean(1), [.025, .975]).tolist()}


def conditional_swap(y, p, groups):
    # Average across every wrong person with the same elicited count.
    own, swapped = [], []
    for value in np.unique(groups):
        take = groups == value
        if take.sum() < 2:
            continue
        block = np.nanmean((y[take, None, :] - p[None, take, :])**2, axis=2)
        diagonal = np.diag(block)
        own.extend(diagonal)
        swapped.extend((block.sum(1)-diagonal)/(len(block)-1))
    return {'n': len(own), 'own_brier': float(np.mean(own)),
            'swapped_brier': float(np.mean(swapped))}


def run():
    x, k, h, small, rate, future_k, future_h, n, dates, later_dates = load()
    pred, config, policy, random = predict(x, k, h, small, rate, n)
    people = len(future_k)
    boot = np.random.default_rng(1742).integers(people, size=(5000, people))
    result = {'fit_n': n, 'test_n': people, 'original_dates': dates,
              'later_dates': later_dates, 'settings': config}
    for task, y, previous in [('patience', future_k[:, ~small], k[n:, ~small]),
                               ('safety', future_h, h[n:])]:
        scores = {key: losses(y, p) for key, p in pred[task].items()}
        pairs = [(key, 'population') for key in scores if key != 'population']
        pairs += [('survey', 'scale_use'), ('other_plus_survey', 'other_task')]
        if task == 'patience':
            pairs += [('pattern', 'count'), ('pattern_plus_survey', 'pattern')]
        common = np.isfinite(previous) & np.isfinite(y)
        repeat = np.nanmean(np.where(common, previous == y, np.nan), axis=1)
        result[task] = {
            'observed': int(np.isfinite(y).sum()),
            'survey_linkage': conditional_swap(y, pred[task]['survey'], np.zeros(people)),
            'repeat_observed': int(common.sum()), 'repeat_accuracy': float(repeat.mean()),
            'forecasts': {a: summary(b) for a, b in scores.items()},
            'contrasts': {f'{a}_vs_{b}': compare(scores[a], scores[b], boot) for a, b in pairs}
        }
    y = future_k[:, ~small]
    curve = {}
    for budget in BUDGETS:
        score = {key: losses(y, p[budget]) for key, p in policy.items()}
        score['random'] = np.mean([losses(y, p) for p in random[budget]], axis=0)
        score['count_all_nine'] = losses(y, pred['patience']['count'])
        score['population'] = losses(y, pred['patience']['population'])
        curve[str(budget)] = {
            'forecasts': {key: summary(value) for key, value in score.items()},
            'adaptive_linkage': conditional_swap(y, policy['adaptive'][budget], np.zeros(people)),
            'contrasts': {'adaptive_vs_'+key: compare(score['adaptive'], value, boot)
                          for key, value in score.items() if key != 'adaptive'},
        }
    result['elicitation'] = curve
    result['count_matched_swap'] = conditional_swap(y, policy['adaptive'][9], k[n:, small].sum(1))
    return result


if __name__ == '__main__':
    with threadpool_limits(1):
        report = run()
    (ROOT / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for key in ('patience', 'safety'):
        print(key, report[key]['forecasts'])
    print('Recorded', len(BUDGETS), 'elicitation budgets.')
