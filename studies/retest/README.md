# Forecasting decisions months later

Three answers to small-reward questions predicted 83.81% of later medium- and large-reward decisions in this panel. Choosing the questions adaptively beat choosing three at random. **The gain over a carefully chosen fixed set was inconclusive on Brier score.** At nine answers, even a model that retained only the person's count of patient choices did well. These results support a stable preference in this task. They give little evidence for a more intricate individual decision rule.

Run from the checkout with the root dependencies installed.

```sh
python -m studies.retest.experiment
python -m studies.retest.test_retest
```

The first run downloads five checksum-verified files into the ignored data cache. [results.json](results.json) contains the scores, paired uncertainty intervals and fitted settings. Lower Brier score is better. Accuracy uses a 0.5 threshold. Both metrics average over observed questions within each person, then over people.

## Survey transfer and simple alternatives

[Enkavi et al., PNAS 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6431228/) describe the Self-Regulation Ontology battery and report a mean 111-day gap between occasions. The [pinned data release](https://github.com/IanEisenberg/Self_Regulation_Ontology/tree/4e6e837fb5aaca87ed5914fd9be251156f43eec9/Data) contains 522 initial participants and 151 retest IDs. Joining by worker ID gives 150 pairs. Training and five-fold model selection use only first-occasion records of the other 372 people. No retest answers enter fitting or query selection. The [original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5801197/) reports compensation and bonuses. We could not confirm payment of the specific amounts displayed in these tasks.

We predict choosing the larger, later payment on 18 Kirby items (2,700 responses) and choosing the safer gamble on ten Holt–Laury items (1,486 observed responses). Inputs come from the first occasion only. Each cell gives Brier score and accuracy.

| Input | Later payment | Safer gamble |
|---|---:|---:|
| Reference rate per item | .16437 / 76.00% | .11749 / 83.13% |
| Mean and spread of raw survey answers | .16437 / 76.00% | .11694 / 82.59% |
| Means by questionnaire | .16031 / 76.93% | .11598 / 82.98% |
| All 593 survey items | .15852 / 77.44% | .11502 / 82.97% |
| Other choice task alone | .16274 / 76.89% | .11668 / 83.07% |
| Other choice task plus survey | .15878 / 77.26% | .11473 / 83.24% |
| Agreement with person's original answer to the identical item | 83.74% | 83.52% |

The survey improved later-payment Brier score over the population rate by .00585 (95% interval .00229 to .00926). The safety gain was .00247 (−.00157 to .00632). Giving each person every other person's survey prediction in turn worsened Brier score to .16714 and .12029. The latter diagnostic alone cannot establish useful performance over the population rate. Neither choice task on its own clearly improved prediction of the other one.

“Other choice task” means up to ten old lottery responses for predicting patience, or 27 old delay choices for predicting safety. Repeat agreement uses the 2,700 and 1,481 pairs observed twice. It is a noise reference. A forecast of the most probable decision can outperform a single previous answer. These are withheld records of items participants encountered in the original study. The experiment cannot establish transfer to situations a participant has never seen.

The survey comes from the original subject-by-item matrix, excluding the identifier. Only the two individual task files supply choice data. The code excludes practice trials and validates the binary codings against recorded choices. It ignores reaction times, dates as predictive fields, scores from the publisher, group-level imputations and retest surveys. Features use fold-specific standardization with missing entries replaced by the training mean. Missing training labels contribute zero residual to the centered regression. Model selection compares the item mean, linear ridge and Gaussian kernel ridge at four penalties. Convex mixtures use out-of-fold predictions.

## Which decisions are worth observing?

The only available personal evidence in this comparison is a subset of nine original small-reward choices. The model starts with equal weight on each reference person. When a revealed choice disagrees with a reference profile, the model multiplies that profile's odds relative to a matching one by 0.025 / 0.975. Five-fold Brier loss on the initial reference cohort selected this mismatch probability. The forecast is the weighted mean of the reference people's 18 target decisions. The next question maximizes the average predicted reduction in squared error across those 18 decisions. For binary candidate Q and target T, the reduction under this model is Cov(Q,T)² / Var(Q). This is a one-step criterion, related to [prediction-oriented active learning](https://arxiv.org/abs/2304.08151).

| Earlier decisions revealed | Uniform random | Best fixed set in cross-validation | Adaptive | Adaptive accuracy |
|---:|---:|---:|---:|---:|
| 1 | .14786 | .13409 | .13409 | 81.07% |
| 3 | .13188 | .12563 | .12148 | 83.81% |
| 5 | .12545 | .12430 | .12219 | 83.56% |
| 9 | .12256 | .12256 | .12256 | 83.67% |

We replaced a preliminary 64-order random estimate with exact averaging of losses over every subset and added exhaustive fixed-set selection after the first evaluation. The adaptive forecasts were unchanged. At three questions, the Brier gain over random was .01040 (.00356 to .01744). Over fixed, it was .00415 (−.00187 to .01010). The accuracy gain over fixed was 1.59 percentage points (0.30 to 2.85). Intervals use 5,000 paired person bootstraps, conditional on the reference cohort and fixed questions, without correction for multiple comparisons. This replays existing answers. A prospective interview could produce order effects.

A separate hyperbolic discounting model learns a distribution over discount rates and choice noise from the small-reward reference decisions alone. It extrapolates using the threshold log((later / now − 1) / delay). Using its own adaptive questions it reached .13777 at three answers. The empirical method has an important information advantage here because it sees the other participants' target decisions.

At nine answers, ridge on the whole answer pattern achieved .11763 versus .11812 for a kernel trained on the count alone. The gain was .00049 (−.00222 to .00322). Original-cohort validation gave the survey zero additional weight when combined with the pattern predictor. Exchanging the nine-answer adaptive forecasts among people with equal counts changed .12256 to .12312. The empirical adaptive model also grew slightly worse from three to nine answers. Its mismatch parameter was optimized for transfer within the original occasion and may be too confident across months. This last explanation remains a hypothesis.
