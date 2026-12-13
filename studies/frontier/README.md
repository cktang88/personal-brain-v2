# Do individual forecasts add information beyond released model predictions?

A separate study of 18 decisions from Twin-2K-500. The **validation-selected human-profile model** reduced mean ranked probability score (RPS) from 0.14558 for population frequencies to **0.12182** on 458 held-out adults. A ridge model on the same profile and three historical model outputs reached 0.12315. That last increment is small. Adding the three historical simulations to the selected method changed RPS by less than 0.00005, with an interval spanning no effect.

This is a **known-question benchmark**. The reference cohort answered these 18 questions. Test participants had also seen these questions before. We exclude their earlier answers to the targets from all predictors and report those answers separately for context. This establishes transfer between questionnaire blocks under repeated measurement. It cannot establish performance on a new dilemma, behavior, or an inaccessible personal belief.

## Run from the checkout

Install the repository requirements and use the following commands.

```sh
python -m unittest studies.frontier.test_frontier
python -m studies.frontier.run
python -m studies.frontier.run --test --recent
```

The first experiment command writes [validation.json](validation.json) only. Omitting `--recent` on the second command produces [test.json](test.json) without the two additional releases. The complete run uses a CPU, no API key and about 36 MB of checksum-pinned downloads, cached under an ignored local `.cache/`. It took roughly a minute in this environment. No personal records are included in the result files. Reproduced with Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and scikit-learn 1.8.0.

## Design

- Split the 2,058 waves 1–3 rows with NumPy `default_rng(7301).permutation(2058)`. The first 1,300 supply reference data, 300 select regularization and the method, and 458 supply the test. The reference set stays fixed after selection.
- Evaluate 8,244 actual wave-4 answers. QID287 has ten five-point positions on public policy. QID288 and QID289 have four seven-point assessments each of the benefits and risks of bicycles, alcoholic beverages, chemical plants and pesticides. They are common to everyone. Product prices and presentation positions vary between people, so this study omits the purchase block.
- Profile inputs are the 14 demographic questions, including political party and ideology, plus 229 earlier ratings from 15 personality and value matrices. Exclude health symptoms and every column that occurs again in wave 4. Mean imputation uses reference responses only. Waves 1–3 responses to the same 18 questions appear only in the retest comparison.
- Never join by row position across files. [panel.py](panel.py) aligns participant IDs and verifies every target against independently formatted copies in both waves, including the nonconsecutive row IDs on QID287. During fitting the script masks every test outcome with NaN.
- The original release has three full-coverage historical comparisons used here. GPT-4.1 used a JSON profile. GPT-4.1-mini and Gemini 2.5 Flash used text profiles. These authors' archived runs used their broader wave-split persona protocol. We did not re-prompt the models. Different profile contents, prompts, sampling and possible exposure to public benchmark data limit any model ranking.

## What was learned

For each ordinal item, predict the vector of probabilities that a person's answer exceeds each threshold. A kernel describes similarity between people for one source of evidence. The six human sources are party and ideology, other demographics, relative priorities among 24 values, six environmental attitudes, 199 remaining trait ratings and a histogram of how the person uses five-point scales. Each archived model contributes a separate source made of its responses to all 18 prompts.

1. Center each source on the reference sample. Estimate scale use after subtracting the linear prediction from party and ideology. Regress each remaining source on party, ideology and scale use and retain its residual. Keep the two anchor sources as predictors. This reduces double counting of correlated evidence. These are statistical controls, with no causal interpretation.
2. Form each source's linear Gram matrix and divide by its mean training diagonal. Construct the same matrix for human threshold responses within each target family. Use nonnegative least squares to predict these target similarities from the source similarities on all 844,350 distinct unordered reference pairs. Leaving out self-pairs prevents a view from scoring well just by distinguishing a person from everyone else.
3. Sum the source kernels with their learned coefficients. For each family, predict centered threshold probabilities by kernel ridge regression. Set the ridge penalty to a validation-selected multiplier times the remaining diagonal variance, floored at 0.05. Clip and sort survival probabilities to enforce valid ordered distributions.

The first version skipped the regression in step 1. On validation it reached 0.12350 for human profiles and 0.12409 for combined evidence. In the combined policy kernel, simulations absorbed nearly all of the party signal. Residualizing gave 0.12335 and 0.12339 respectively. We selected the human version. These methods draw on variance-component estimation, multiple-kernel learning and ordinal regression. They provide a testable modification, without establishing methodological novelty.

## Primary holdout

Lower RPS and normalized mean absolute error (MAE) are better. Exact choice uses the mode, MAE uses the median. Ties use the lowest category. Each person and item receives equal weight. RPS averages the squared errors of the threshold probabilities within each item, so a single point prediction treated as certain has RPS equal to its normalized absolute error. Raw sampled answers have no stated probabilities and are disadvantaged by this convention. The main comparisons give each historical model the same reference labels for multivariate ridge calibration.

| Predictor | RPS | MAE | Exact | Matched assignment |
|---|---:|---:|---:|---:|
| Reference frequencies | 0.14558 | 0.21286 | 36.35% | 50.0% |
| Party and ideology | 0.13023 | 0.18999 | 38.65% | 50.0% |
| All demographics | 0.12939 | 0.18747 | 39.77% | 63.3% |
| GPT-4.1 calibrated | 0.12983 | 0.18845 | 39.37% | 56.9% |
| GPT-4.1-mini calibrated | 0.12775 | 0.18751 | 39.85% | 60.2% |
| Gemini 2.5 Flash calibrated | 0.13039 | 0.18995 | 38.72% | 54.1% |
| Ridge on historical outputs | 0.12775 | 0.18704 | 39.92% | 59.5% |
| Ridge on human profile | 0.12454 | 0.17860 | 41.04% | 73.6% |
| Ridge on all sources | 0.12315 | 0.17828 | 41.84% | 73.0% |
| ExtraTrees on all sources | 0.12347 | 0.17877 | 41.57% | 68.3% |
| Demographics and scale use only, learned weights | 0.12497 | 0.18008 | 42.81% | 68.0% |
| Human sources without residualization | 0.12223 | 0.17475 | 42.84% | 73.9% |
| **Selected human sources** | **0.12182** | **0.17414** | **42.54%** | **75.3%** |
| Residualized human and historical sources | 0.12178 | 0.17565 | 42.98% | 74.6% |
| Earlier human answer, point reference only | 0.13384 | 0.13384 | 54.57% | 97.1% |

For the selected model, the 95% interval for RPS is 0.11827 to 0.12533 and the interval for exact choice is 41.27% to 43.84%. The selected model improved RPS over calibrated mini by 0.00593 (95% interval 0.00412 to 0.00771), pooled ridge by 0.00133 (0.00031 to 0.00233), and demographics plus scale use by 0.00315 (0.00177 to 0.00459). It lost 0.00004 to the combined model (gain interval −0.00053 to 0.00046). These are paired percentile intervals from 4,000 participant bootstraps conditional on the fitted models and these questions. They do not account for choosing among methods or uncertainty across possible questions. The control using demographics and scale use alone slightly beat the selected model on exact choice. The earlier human answer was much better on exact choice and MAE. A point forecast's RPS should not be interpreted as a human ceiling.

**Identity check.** For each of 15,258 pairs of test participants with identical stated party and ideology, remove each person's average within each of the three families from both prediction and truth. Use expected ratings normalized to the scale range. Score which assignment of forecasts to people has the lower total squared error, awarding half for ties. The 75.3% figure measures this two-person assignment task, distinct from the 42.54% exact-answer rate. Pairs share people. A jackknife deleting each person and all their pairs together gives a standard error of 1.71 percentage points, or an approximate normal 95% interval of 72.0% to 78.7%. As a second check, substituting a randomly chosen different profile within each stratum raises RPS by 0.01745 on average over the 457 eligible people, computed exactly over all possible substitutes. Both controls leave other demographics and response tendencies available. These results cannot isolate unique cognitive mechanisms.

**Where it fails.** Relative to reference frequencies, the selected RPS falls from 0.16427 to 0.12615 on policy, from 0.13224 to 0.12377 on benefits, and from 0.11218 to 0.10904 on risks. The clearest predictive power comes from policy judgments, where the inputs explicitly include party and ideology. The ability to anticipate a person's assessment of risks remains weak.

## More recent models and the importance of matching data budgets

Two later public replications cover fewer people. The rows below compare the same individuals in each model's archive. We retained their original assignment to fit, validation and test, recomputed profile transforms using only the smaller reference set, and retuned regularization using only its validation participants. Each hybrid includes **only the model in that row** and the human profile. The matched-budget check was added after inspecting the unequal-budget results, so it is exploratory.

| Released model | Fit / validation / test | Calibrated model RPS | Human profile RPS | Hybrid RPS | Human gain over calibrated model, 95% interval |
|---|---:|---:|---:|---:|---:|
| [Gemini 3.8 Flash](gemini38.json) | 133 / 26 / 41 | 0.12378 | 0.12394 | 0.12276 | −0.00017 [−0.00681, 0.00613] |
| [Claude Sonnet 5.5](sonnet55.json) | 181 / 47 / 72 | 0.12703 | 0.12411 | 0.12436 | 0.00292 [−0.00056, 0.00656] |

**No reliable improvement over these newer calibrated models is established.** The intervals for the hybrid's improvements also include zero. The two rows use different test people and should not be used to rank the models.

The JSON files expose three distinct analyses.

- `matched_budget` gives the comparison above. RPS for simple ridge on the human profile and the respective model is 0.12049 and 0.12488.
- `intersection` evaluates the original 1,300-person learner on the same 41 or 72 test people. It attains 0.11645 and 0.11839, respectively. The available model calibration sets are much smaller, so this comparison confounds training budget with method.
- `exploratory` refits the original predictors excluding **every** person in the respective public archive from fitting and validation. This gives larger evaluation sets of 200 and 300 people. There is no independent matching archive left for supervised calibration of these newer predictions. The human learner scores 0.11956 and 0.12128 against population scores of 0.14572 and 0.14406. Some of these people informed the original study's development, so this rerun is a sensitivity check.

### Sources and transformations

1. O. Toubia, G. Z. Gui, T. Peng, D. J. Merlau, A. Li and H. Chen, [Twin-2K-500](https://arxiv.org/abs/2505.17479) (2025). [Dataset and historical simulations](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500/tree/f883165a3026fde855dfd448e0cd16443ab257b6), CC BY 4.0. The release reports self-selected survey responses and simulated models' imputed answers. Our 18-item score with wave 4 as the human target differs from the authors' benchmark.
2. P. Bajaj, [When the Average Looks Right](https://github.com/Puneet-Bajaj-IITM/simulated-crowds-eval/tree/3c9dfbce7bc82825c721b987a0d07973d072b9db) (2026), [Zenodo](https://doi.org/10.5281/zenodo.24559151). Used three temperature-1 text-twin draws per participant from `gemini-3.8-flash_main.jsonl.gz`. In Q1, Q19 and Q20 use the numeric position consistently, including one text-position discrepancy in a policy response. Exclude the demographic-only condition.
3. H. Park, [When Should a Digital Twin Ask Its Human?](https://github.com/ChloePark85/twin-deferral/tree/667149917fc1960973bd856455ed13988f15bde5) (2026), model outputs CC BY 4.0. Used all six default-sampling `full_text_compact2` answer files, including the one named `greedy_ans`. We average over available draws per person and item. Sixteen of 32,400 positions are missing, with at least one draw for every item. Confidence files are excluded.

For both newer releases [recent.py](recent.py) converts each draw to a threshold survival function and averages before fitting or scoring. The same 18 wave-4 human answers supply ground truth throughout. Model names and prompting provenance follow the publishers. We did not independently verify hosted model identities or that public questions were absent from pretraining.
