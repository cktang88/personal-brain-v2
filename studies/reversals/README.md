# Predicting who disagrees, twice

Two people rate the same pair of policies in opposite orders. Each gives the same strict ordering again at a later survey. **Given only sixteen ratings on other topics, can the system match the two orders to the right people?**

The strongest reproducible observation here is the difference between asking about *topics* and estimating *relationships between questions*. A learner using the latter reached 65.7% on this matching task, compared with 60.4% for signed features with the same interview. Most of the gain came from language-model estimates. The evidence for a distinctive advantage over direct language-model prediction is weak.

## Run locally

The prototype includes the small aggregate [interview model](interview.npz) and the frozen wording annotations. The interview needs no download, collects no identifiers, saves no personal answers and makes no model calls. It predicts ten self-ratings about work habits. Skip a question with Enter or stop early with q. The replay requires public datasets on first use.

```sh
python -m brain.relations --interview
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m studies.reversals.run
python -m studies.reversals.links
python -m studies.reversals.direct
```

Here is how to use [the fitted estimator](../../brain/relations.py) with a different intelligence. The vector stores evidence for this interview and alone cannot interpret new sentences. Supply the same interview identifiers in a new table of signed question associations, plus estimated item means. Use a separate state per person. Treat a stored vector as sensitive.

```python
import numpy as np
from brain.relations import example

model, prompts, targets, prior, links = example()
answers = np.full(len(model.prompts), np.nan)
for i, name in enumerate(model.prompts):
    rating = input(prompts[name] + " [1–5, Enter skips] ")
    if rating:
        answers[i] = float(rating)
    state = model.encode(answers)
    expected = model.predict(state, prior, links)
```

## One score for a particular kind of individuality

The [plan](plan.md) explains the timing of each experiment. This reuses [Twin-2K-500](../../research/methods.md) participants and outcomes. Each cold predictor uses responses from 1,300 reference people to **other** questions only. We withheld both waves of the target policies from these cold predictors. An explicitly privileged control learns from reference people's early policy responses.

Of 20,610 possible person-by-policy-pair comparisons from the 458 test people, 8,860 had the same strict order on both occasions. 443 people contributed at least one. A comparison disappears from this analysis if there was a tie or a reversal. This selection favors reliable judgments. It does not estimate accuracy on the rest. A repetition is evidence of consistency over two measurements, with no guarantee of long-term stability.

For each of the 45 question pairs A,B, let a person's score be their predicted rating for A minus B. Take one person who consistently ranked A higher and one who consistently ranked B higher. Credit the prediction if the former score exceeds the latter, half for ties. Average all such pairs of people, then average the 45 item-pair scores equally. This is a mean area under the ROC curve (AUC). Any fixed popularity order or respondent-wide additive offset alone scores 50%. Scale use and group cues can still help. Correct matching does **not** require predicting opposite absolute orders. We therefore report ordering accuracy and recall of repeated rankings against the earlier reference mean as separate outcomes.

## What to ask before knowing the future topic

The [interview designer](../../brain/rank_design.py) assigns each source item a within-person rank score by averaging comparisons with that person's other answers. It discounts redundant directions, then selects the question with the largest expected reduction in error for these rankings. Cross-products between estimates from separate halves of the reference cohort give credit for agreement. The raw coverage comparator instead targets all standardized source responses. All the planned interviews are fixed before observing an individual. The same signed portable learner scores every design.

| Interview | 4 answers | 8 | 16 | 25 | 32 |
|---|---:|---:|---:|---:|---:|
| Optimized for development topics | 52.1% | 55.6% | 56.1% | 56.5% | 59.9% |
| Uniform random | 55.4% | 58.3% | 59.2% | 60.2% | 60.5% |
| Random, balanced across source topics | 59.6% | 60.4% | 60.5% | 55.0% | 55.4% |
| Raw coverage | 59.0% | 59.6% | 60.2% | 61.3% | 62.1% |
| Ranking coverage | 60.5% | 60.2% | 60.4% | 60.3% | 61.5% |

Random methods average scores across 16 seeds. At 16, ranking coverage gained 4.25 percentage points [1.93, 6.46] over the development plan, and −0.13 [−1.69, 1.45] over balanced random. It matched raw coverage within uncertainty. Across the broader survey, raw coverage scored better on average than the ranking design at 16 prompts, 1.221 vs 1.225 MSE on Twin and 1.287 vs 1.326 on taste. A longer interview can remove the very questions needed to infer a mapping, since the original portable training convention excludes the probes as model outputs. [All budgets](results.json) include an alternative retaining those outputs, identified by the suffix `_keep`.

## Estimating how one answer changes the forecast for another

We froze the same 16 ranking-coverage prompts. Three fresh GPT-6-family agents each read only the [source texts](rank_coverage.csv) and [target texts](questions.csv), estimating a 16 × 10 array of plausible marginal correlations. The instructions emphasized, respectively, ordinary survey correlations, contrasts among targets and shared factors. Neither actual human data nor model-generated respondents were provided. We averaged the three arrays to obtain R. These are unvalidated estimates, which can incorporate stereotypes or pretraining knowledge. They require 480 estimates for ten new questions. A second test used [work and creativity items](work.csv), previously included in another study as historical inputs. They have **one** occasion only. A fourth agent independently assigned their [signed features](work_features.csv).

Let x denote the observed interview answers standardized using reference means and standard deviations, and C the reference correlation matrix of these interview items. Use only the observed coordinates. The portable state is z = (C + 0.35 I)⁻¹x. Predict the target prior plus Rᵀz, clipped to the scale. A correlation is treated as a rating shift assuming one unit target standard deviation. Conditioning discounts evidence repeated across related prompts. The direct-link control uses x in place of z. A separate penalized solution minimizes squared discrepancy between implied and proposed links plus a penalty on the coefficients. This is regularized linear prediction and depends on the proposed relationships. No new cognitive law is implied.

| Forecast | Repeated policy assignment | Exclude 3 green policies | Strict work assignment | Policy MSE | Work MSE |
|---|---:|---:|---:|---:|---:|
| Wording prior | 50.0% | 50.0% | 50.0% | 1.723 | 0.986 |
| Fixed signed features | 60.4% | 59.0% | 63.6% | 1.625 | 0.924 |
| Direct links | 64.7% | 65.4% | 66.5% | 1.599 | 1.121 |
| Conditioned links | 65.7% | 66.5% | 66.6% | 1.591 | 0.899 |
| Penalized fit | 65.8% | 66.6% | 66.7% | 1.590 | 0.903 |
| Privileged supervised ridge | 69.7% | 71.2% | 68.6% | 1.421 | 0.801 |

MSE uses all available first ratings, on 1–5. The 15,488 strict work comparisons exclude ties. [Full results](links.json) include each annotator alone and removing each input. Conditioned links improved assignment over fixed features by 5.35 points [3.09, 7.48] on policy and 3.02 [1.56, 4.53] on work. Against direct use of the same proposed links the gains were 1.02 [0.27, 1.78] and 0.14 [−0.64, 0.96]. Removing the environmental purchasing question reduced policy assignment to 60.2% while work remained at 66.4%. One answer accounted for much of the useful signal. This weakens the case for broad transfer.

**Predicting the individual order remains hard.** Of the 8,860 stable comparisons, 2,822 ran against the early reference mean. The conditioned model got 67.3% of all stable orders right but only 32.7% of the exceptions. The unconditioned version got 67.7% overall and 37.3% of exceptions. Optimizing assignment alone can hide this weakness.

## Matched direct language-model challenge

The remaining 170 test people had been omitted from the two previous direct-model comparisons. Four new agents each saw a disjoint packet of 42 or 43 anonymous profiles and the same input and target texts. Each returned one-decimal expected ratings for 20 questions, with no lookup, fitting or access to outcomes. The local estimator had the extra resource of 1,300 reference histories and fixed annotation tables. [Scoring](direct.py) uses the archived forecasts locally. The optional `--packets` mode recreates sensitive input packets in the local temporary directory. The reported scores compare to real answers and do not use the model's forecasts as ground truth.

| Method | Policy assignment | Work assignment | Policy MSE | Work MSE | Joint MSE |
|---|---:|---:|---:|---:|---:|
| Direct model | 62.6% | 64.9% | 1.468 | 0.930 | 1.199 |
| Conditioned links | 64.9% | 66.4% | 1.579 | 0.922 | 1.251 |
| Conditioned, rounded to tenths | 63.9% | 66.5% | 1.581 | 0.920 | 1.251 |
| Exploratory blend | 64.0% | 66.1% | 1.469 | 0.920 | 1.195 |

Both assignment advantages for the unrounded local forecasts include zero, +2.28 points [−0.57, 5.12] and +1.51 [−0.25, 3.19]. Direct prediction reduced overall rating MSE by 0.0516 [0.0214, 0.0810]. After seeing this gap we tried replacing local item means with the direct model's means over the same unlabeled batch, then averaging the resulting personal predictions with the direct model. The joint MSE improvement over direct was inconclusive, 0.0044 [−0.0056, 0.0147]. Small assignment advantages for the blend ceased to be conclusive after rounding to matched precision. [Breakdown and controls](direct.json).

All 95% intervals here use 3,000 paired resamples of people. For AUC the bootstrap uses first-order participant influences, preserving the dependence from all comparisons for that person. Intervals hold prompts, fitted weights, target items and model outputs fixed. An exact model snapshot is unavailable. These comparisons reuse public panels, have many exploratory variants and lack multiplicity adjustment. They cannot establish an advantage on a new population, a unique mental mechanism or a commercial advantage.
