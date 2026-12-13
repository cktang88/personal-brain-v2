# How much does one person's judgment transfer to a new moral dilemma?

**A person's history helps estimate the strength of some judgments. Predicting when someone will reverse a common ranking remains difficult.** With eight random ratings, the selected model reduced mean squared error on within-story differences by 7.0% relative to a population forecast. It improved over a flexible scale-use control for 41 of 96 held-out people. Gains over ordinary direct ridge were uncertain. At the same budget, adaptive questions recovered only 50 of the 341 strict rankings that disagreed with the population forecast, counting ties as half credit.

## Reproduce

From the repository root, after installing the project requirements, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python studies/trolley/experiment.py validate
python -m unittest studies.trolley.test_experiment -v
python studies/trolley/experiment.py test
```

Only NumPy and SciPy are needed for this study. Validation downloads a [pinned 574 KiB CSV](https://raw.githubusercontent.com/rmcelreath/rethinking/e3c265b5f63744375e1ff77df1cf56deb314c0bb/data/Trolley.csv) once, verifies its SHA-256 and puts it in the ignored local `.cache/` folder. To run offline, place the same file at `studies/trolley/.cache/Trolley.csv`. [validation.json](validation.json) records each fold's grid, loss, selected penalties, split sizes, data digest and source digest. The test stage checks that configuration and writes [results.json](results.json). No participant identifiers or individual answers appear in either artifact.

## Human data and what was hidden

[Cushman, Young & Hauser (2006)](https://doi.org/10.1111/j.1467-9280.2006.01834.x) studied judgments of moral dilemmas. The [rethinking documentation](https://github.com/rmcelreath/rethinking/blob/master/man/Trolley.Rd) describes this release, provided by Fiery Cushman. All 331 participants have a 1–7 appropriateness rating for all 30 vignettes. The 9,930 observations cover 12 base stories with two to four variants each. The model sees three treatment attributes, the presence of action (`action2`), contact and intention. Contact implies action. This gives six possible combinations. No demographics, presentation order, full prose or synthetic labels enter the models. Access to research data implies no assurance about commercial reuse.

* **People.** A seeded split assigns 170 people to prior fitting, 65 to development, and 96 to testing. Each final fit uses the 235 non-test people. Every test participant starts with zero observed answers.
* **Stories.** Each of 12 outer folds removes a whole story across all people before fitting or selecting that fold's penalties. The target supplies only its treatments. For validation, hold out a second story and predict answers from development people, fitting only on the 170. Skip inner folds with fewer than two source stories per treatment. This yields 7–11 inner folds per outer fold. Method development used aggregate development results across these stories. A new corpus is needed for external validation.
* **Budget.** Each outer fold starts afresh. Compare prefixes of 2, 4, 8 or 16 ratings from the other 11 stories. Random support uses 64 shared permutations per fold at test, averaging scores over draws. Validation uses eight. An extra test at eight removes every target treatment combination from the new person's allowed questions. The training population still supplies examples of those treatments in other stories.
* **Scope.** The experiment tests new stories within moral dilemmas. All six treatment combinations recur. A participant can answer a question used as a target in a different fold. There is no transfer of a fitted personal state across folds.

## Development and model

We started with personal ridge, direct collaborative ridge, response-style adjustment and two hierarchical covariance estimates. In the first grid, direct and naïve ridge reached their minimum loss at the largest penalty. Extending the range from 4 to 16 confirmed the minimum at 4 for both. Variable use of the response scale in the fitting cohort motivated an additional mixture with a matched style-only version. The best average inner validation contrast errors at a fixed grid value were 2.741 for linear style, 2.699 for direct ridge, 2.702 for naïve covariance, 2.686 for disjoint covariance, 2.731 for mixture style and **2.673 for the full mixture**. Each outer fold selected penalties independently. Before examining test scores, we chose the full mixture at eight random answers against its style-only projection as the main comparison. Other comparisons are exploratory.

The proposed estimator treats similar ratings on variants of one story as potentially story-specific. For each pair of treatment types, it averages the sample covariance of source items **from different stories**. Eigenvalue clipping makes this six-by-six matrix, V, positive semidefinite. Subtract the fitted treatment covariance from empirical item covariance. The average remaining covariance of different items within a story estimates a nonnegative story variance. The remaining diagonal gives a noise variance with a small positive floor.

For a participant's observed items S, let Z encode treatment, H encode shared story, and r be their ratings minus the fitted means of those exact items. For target treatments T, the conditional adjustment to the source treatment means is

```text
V[T, :] Zᵀ (Z V Zᵀ + story_variance H + λ noise_variance I)⁻¹ r
```

The mixture fits this model separately in thirds of the reference cohort sorted by the spread of their source ratings. Mixture weights update with the Gaussian likelihood of the new person's revealed answers. Likelihood uses unscaled noise, while conditional predictions use a validation-selected multiplier λ. The style control projects each component's profile onto an intercept and a nonnegative multiple of the population treatment profile. This allows a nonlinear response to history while preserving the population ordering.

The adaptive policy conditions the three Gaussian components after each answer. At each step, compute the joint covariance of each candidate question with every target contrast, including covariance between component means. Query the item maximizing the sum of squared covariances divided by predictive variance. This is a one-step linear variance-reduction approximation for a mixture. The policy knows which future comparisons matter. The simulator reveals one recorded answer per requested question. The nonadaptive design performs the same calculation for a single Gaussian, whose covariance update is independent of the answer.

## Results on held-out people

The primary metric averages squared errors of predicted **differences** over all pairs of variants within a story, then equally across stories and people. This cancels a respondent's additive rating shift. Lower values are better.

| Method | 2 ratings | 4 ratings | 8 ratings | 16 ratings |
|---|---:|---:|---:|---:|
| Personal mean, no cohort | 3.476 | 3.476 | 3.476 | 3.476 |
| Personal semantic ridge, no cohort | 3.376 | 3.269 | 3.085 | 2.874 |
| Population treatment means, zero answers | 2.925 | 2.925 | 2.925 | 2.925 |
| Direct collaborative ridge | 2.873 | 2.827 | 2.762 | 2.679 |
| Naïve treatment covariance | 2.870 | 2.823 | 2.755 | 2.673 |
| Disjoint covariance | 2.862 | 2.813 | 2.743 | 2.665 |
| Mixture, scale and shift only | 2.887 | 2.853 | 2.820 | 2.791 |
| Mixture, matched wrong person | 2.868 | 2.861 | 2.866 | 2.903 |
| **Mixture, random** | **2.844** | **2.788** | **2.721** | **2.651** |
| Mixture, fixed design from disjoint model | 2.845 | 2.711 | 2.649 | 2.631 |
| Mixture, adaptive | 2.723 | 2.670 | 2.638 | 2.639 |
| Naïve covariance, own fixed design | 2.840 | 2.759 | 2.683 | 2.628 |

The no-cohort ridge uses a fixed scale midpoint, an intercept, three physical attributes and two intention interactions. It needs only the new person's support ratings. Direct ridge regresses the average rating for each treatment on exact source items. Naïve covariance uses the covariance of source treatment means without adjusting for shared story or measurement noise. The matched control assigns each participant a different person's complete forecast by minimizing the total squared discrepancies in observed mean and standard deviation. It is a diagnostic with approximate matches. In the JSON, `_same` denotes the fixed question sequence selected by the single disjoint model, `_design` each model's own fixed sequence, and `_adaptive` the mixture's answer-dependent sequence.

### Uncertainty and individual differences

Positive entries represent paired reductions in contrast MSE. The 95% percentile intervals use 5,000 paired bootstrap draws. People-only resampling keeps stories fixed. Crossed resampling draws people and stories independently and is a sensitivity check with just 12 overlapping folds. Both condition on the fitted cohort, hyperparameters and query draws. Wrong-person matching couples participants and is held fixed during resampling. These intervals are descriptive, without adjustment for multiple comparisons.

| Comparison at 8 answers | Reduction | People interval | Crossed interval | People improved |
|---|---:|---:|---:|---:|
| Random mixture over scale-only mixture | 0.098 | [0.004, 0.223] | [−0.042, 0.309] | 41/96 |
| Random mixture over direct ridge | 0.041 | [−0.009, 0.100] | [−0.023, 0.121] | 48/96 |
| Random mixture over matched swap | 0.145 | [0.084, 0.224] | [0.030, 0.312] | 71/96 |
| Random mixture over population | 0.204 | [0.075, 0.375] | [0.029, 0.482] | 54/96 |
| Adaptive mixture over random mixture | 0.083 | [0.028, 0.142] | [−0.017, 0.225] | 51/96 |
| Adaptive mixture over same predictor with fixed design | 0.011 | [−0.036, 0.058] | [−0.067, 0.089] | 53/96 |

The average gain over the scale-only control came from a minority of people. Targeting questions appears useful at low budgets. The comparison against a strong fixed design leaves the additional value of answer-dependent selection unresolved.

### Prediction failures

There are 2,496 person-by-pair comparisons and 1,385 strict preferences after excluding observed ties. Ordering accuracy pools strict comparisons and awards half credit for predicted ties. The population order was wrong on 341 of these. Rating RMSE uses equal story weights.

| Eight observed answers unless specified | Rating RMSE | Ordering accuracy | Accuracy on population errors |
|---|---:|---:|---:|
| Population, zero answers | 1.867 | 75.38% | 0.00% |
| Personal semantic ridge | 1.521 | 66.32% | 44.89% |
| Direct collaborative ridge | 1.486 | 75.86% | 9.41% |
| Mixture, random | 1.455 | 75.44% | 10.44% |
| Mixture, adaptive | 1.435 | 76.46% | 14.66% |

The adaptive ordering gain over population was 1.08 percentage points with a people-only interval of [−0.22, 2.44]. With no target treatments in the new person's history, the random mixture scored 2.760 contrast MSE and 74.81% ordering accuracy. The contrast improvement over scale-only in that harder setting was 0.065, with a people-only interval of [−0.010, 0.163]. No-cohort ridge rose from 58.25% strict ordering accuracy at two random answers to 70.77% at 16. Its better recovery of dissent came at the cost of frequent reversals of correct population rankings.

The small set of structured attributes cannot encode the details of an unfamiliar story. Ratings are ordinal and the squared-error model assumes equal spacing. There are no repeat measurements here to separate judgment instability from prediction error. Offline replay cannot measure how answers would change under a different question order. A meaningful next experiment would test new story families, independently repeated judgments and a prospective comparison against simple targeted elicitation.
