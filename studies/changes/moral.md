# Three questions about a new moral judgment

**Lookahead lost to greedy selection on 11 of 12 stories.** The model predicted differences in a person's judgments more accurately with their own three answers than with another person's answers. Using a simple population forecast still gave lower average error.

Run from the repository root with the project requirements installed.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m studies.changes.moral
```

[The script](moral.py) reuses the [Cushman et al. data and participant split](../trolley/README.md). The same people have already been evaluated in the earlier study, so this is an exploratory comparison. [The output](moral.json) includes the partitions, story-level scores and paired intervals.

## What the learner sees

Each fold holds out one complete story for all people. Six other stories supply examples of how 235 reference participants change their judgments. Five separate stories supply binary probes, one per vignette. A probe is positive if the observed rating exceeds 4 on the 1–7 scale. Each of 96 held-out people answers exactly three probes per interview. We average **losses** across 12 seeded partitions per fold. Partitions depend only on the story and treatment design and are shared by all people.

The target is every pairwise difference in the held-out story's original ratings. Each reference person's analogous differences come from fitting their six estimation stories with a story intercept and effects for six combinations of action, contact and intent. A connected design makes the differences identifiable. This allows indirect estimation where two treatments never co-occur elsewhere. Transfer assumes stable treatment effects across stories.

## Mean squared error of the differences

We average pairs within story, partitions within fold, then stories and people equally. Positive gains favor lookahead. Intervals below use 5,000 paired participant bootstrap draws, conditional on the designs and fitted population.

| Method | Error | Lookahead gain and 95% interval |
|---|---:|---:|
| Lookahead | 2.9775 | — |
| Greedy | 2.9353 | −0.0422 [−0.0645, −0.0210] |
| Best fixed triple on reference objective | 2.9420 | −0.0355 [−0.0623, −0.0087] |
| Ordinary least squares on those fixed answers | 2.9506 | −0.0269 [−0.0565, 0.0020] |
| Uniform random triple | 2.9302 | −0.0473 [−0.0868, −0.0021] |
| Reference mean, no questions | 2.9491 | −0.0284 [−0.1011, 0.0584] |
| Zero change | 3.4757 | 0.4982 [0.2975, 0.7264] |
| Lookahead forecast for a different person | 3.1551 | 0.1777 [0.1069, 0.2610] |

All matching policies use shrinkage 8. Random error integrates over every triple. Wrong-person error averages over every other person's forecast, coupling participants. Its interval is descriptive. Resampling both people and stories gives a lookahead gain interval of [−0.0827, −0.0060] against greedy and [−0.0812, 0.0164] against fixed. The 12 story folds share training data.

## Where the gain disappeared

Lookahead improved its optimized leave-one-person-out reference objective over fixed by **0.1111**. Scoring the frozen forecasts against the analogous effects of held-out people gave a gain of **−0.0216** [−0.0462, 0.0041], before switching to the new story. These extra ratings entered only the diagnostic. This reversal is consistent with interview selection overfitting the criterion it optimizes. An independent reference cohort for evaluating candidate policies would help test that explanation.
