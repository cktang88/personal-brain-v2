# Can a person's choices transfer when the value of exploration changes?

**The primary transfer test showed no advantage over pooled prediction.** Given 48 short games, the validation-selected model forecast a person's later choices in long games at 72.09% accuracy. The best pooled model scored 73.02%. The personalized model beat the wrong person's history by 0.050 nats per choice, yet lost 0.009 nats to the pooled model. Correctly identifying whose history belongs to whom is only one test of useful personalization.

## Reproduce locally

Run from the repository root after installing the project requirements.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python studies/horizon/experiment.py validate
python -m unittest studies.horizon.test_experiment -v
python studies/horizon/experiment.py test
python -m studies.horizon.diagnostics
```

The study uses NumPy, pandas and SciPy. The validation stage downloads and verifies the [pinned 6.1 MiB CSV](https://raw.githubusercontent.com/Zak-Hussain/LLM4BeSci/5c2bde51cf44c24880041b016b03ae77e29e9705/choice/choice.csv) once. For an offline run place the file at `studies/horizon/.cache/choice.csv`. The SHA-256 is `e3f94034083aa6de7ac3ffae7874090fbbbb1416e0f679dd4476abdfa379a67c`. [Validation](validation.json) saves choices of model and penalties and checksums the experiment source. The test stage verifies the configuration and saves [all scores and paired differences](results.json). [Exploratory diagnostics](diagnostics.json) check the test scores before splitting them by the balance of forced observations.

## Decisions and timing

[Hussain et al.](https://doi.org/10.3758/s13428-024-02455-8) compiled choices from two studies of the Horizon task. Participants aimed to collect as many points as possible. Four forced trials show rewards from two options. A short game then gives one free choice, a long game gives six. Choosing the less sampled option can yield useful information for subsequent choices only in a long game. [Wilson et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5635655/) describe interleaving and course credit. [Feng et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7862437/) describe the two samples. We make no assumption about cash incentives. This is a retrospective replay in forward game order, with existing human observations.

* **Prediction.** Estimate the probability of option 1 on trial 4, the first free choice in zero-based indexing. Of 144,000 trial rows, 19,200 represent first free choices by 60 people over 320 games each. The code verifies game and trial order. Inputs use the means of the four observed rewards by option, sampling counts, order of forced options, horizon and game index. The parser excludes hidden expected rewards and reaction times. No free-trial reward is used. Changed or masked future choices cannot affect forecasts.
* **Cohort split.** The [separate experiment files](https://github.com/marcelbinz/CENTaUR/tree/c765028d40191967cd7bfc7eab37e58cefbdf847/HorizonTask/data) match the combined file in participant order, task, trial, forced status, horizon and choice after offsetting the second file's IDs by 31. The observed split is 31/29. We use IDs 31–59 as the reference cohort. Each has 160 distinct sequences of four forced options and rewards plus horizon, each occurring twice. Only first presentations are eligible, leaving 4,640 decisions to fit the final prior. IDs 0–30 are held out together and have 320 distinct sequences per person. There are zero exact sequence overlaps across cohorts. This check allows different sequences with the same summary statistics.
* **Chronology.** For each held-out person, sample 4, 16 or 48 eligible first choices made in games 0–159. Predict all eligible later first choices in games 160–319 without further updates. The main comparison uses only short games as history and long games as targets. The same 2,451 long-game targets are reused when history comes from long games or a random mix. The reverse-direction analysis uses 2,509 short-game targets. Budgets count choices revealed to the learner. Participants played intervening games, so these are sparse histories of experienced players.
* **Selection.** Five person-disjoint folds within the 29-person reference cohort choose the pooled model on average log loss across horizons. Then choose a personal model and penalties by log loss averaged over all four history protocols and three budgets. Each validation fold uses the same time boundary with three random nested histories per person. Test scores average 24 nested histories per person. The preselected primary comparison uses 48 short-game choices to predict later long-game choices against the selected pooled model.

## What the models learn

The pooled linear logistic model estimates separate side, observed payoff gap and information preferences for each horizon. The flexible version adds first and last forced option, nonlinear gap terms, information interactions and game-order trends. It won validation. All personal variants except the from-scratch model start with its log odds.

The selected model, `shared`, learns four regularized personal changes to those log odds. They represent option bias, reward sensitivity per 10-point gap, preference for the less observed option and tendency to repeat the last forced option. A Gaussian prior shrinks adjustments toward zero. Logistic maximum a posteriori estimation gives a personal vector, and a Laplace covariance softens predictions when the vector is uncertain. Its central assumption is that a person's adjustments carry over unchanged across horizons.

We challenged this assumption with separate slopes linked by a learned eight-dimensional Gaussian covariance (`hierarchy`) and with likelihood-weighted combinations of the reference people's fitted policies (`library`). Simpler controls fit a side bias or calibrate a nonnegative slope and offset on pooled log odds. The `scratch` version learns four slopes from the person's own observations with a fixed unit Gaussian prior, independent of all reference answers. The `maximize` rule chooses the larger observed sample mean. Its accuracy is interpretable, but its deterministic log loss depends heavily on probability clipping.

Across validation protocols the flexible population forecast scored 0.5224 nats, calibration 0.4746, hierarchy 0.4721, library 0.4688 and shared adjustments **0.4656**. The selected model remained fixed after opening the test scores.

## Held-out evidence

Log loss is in natural units per choice, with lower values preferred. Accuracy gives predicted ties half credit. Each person has equal weight, regardless of target count. The JSON also includes Brier scores.

| History → future target | 4 choices | 16 choices | 48 choices | 48-choice accuracy | Pooled log loss | Pooled accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Short → long | 0.5604 | 0.5633 | 0.5658 | 72.09% | 0.5569 | 73.02% |
| Mixed → long | 0.5593 | 0.5512 | 0.5393 | 72.95% | 0.5569 | 73.02% |
| Long → long | 0.5592 | 0.5489 | 0.5344 | 73.40% | 0.5569 | 73.02% |
| Long → short | 0.4134 | 0.4090 | 0.4012 | 83.61% | 0.4060 | 83.96% |

Positive gains below mean lower log loss for the selected model. The intervals are paired 95% percentile intervals from 5,000 bootstrap samples of the 31 test participants. They condition on the fitted prior, games, history draws and swap assignments. Multiplicity and uncertainty in the training cohort are unaccounted for.

| Comparison at 48 observations | Gain in nats | 95% interval | People improved |
|---|---:|---:|---:|
| Short → long over pooled | −0.0089 | [−0.0348, 0.0186] | 13/31 |
| Short → long over swapped policy | 0.0502 | [0.0235, 0.0791] | 25/31 |
| Short → long over mixed → long | −0.0266 | [−0.0494, −0.0064] | 12/31 |
| Mixed → long over pooled | 0.0177 | [−0.0030, 0.0408] | 17/31 |
| Long → long over pooled | 0.0225 | [0.0005, 0.0455] | 18/31 |
| Long → short over pooled | 0.0049 | [−0.0142, 0.0309] | 13/31 |

The swap control applies another person's inferred policy to the recipient's own future game attributes. Cyclic permutations vary across draws. Swaps couple participants, so their interval is descriptive. In the primary setting the selected model's accuracy difference from pooled was −0.93 percentage points with interval [−2.58, 0.42]. Personal ridge from scratch reached 67.86%, 70.75% and 72.36% with 4, 16 and 48 short-game choices, respectively. Simply maximizing observed sample means reached 72.46%.

### What failed to transfer

Increasing short-game history failed to improve long-game prediction. In exploratory analysis, calibration alone gave a gain over pooled of 0.0140 nats [−0.0024, 0.0355]. Hierarchy and the policy library each gained approximately 0.0117 nats, with both intervals spanning zero. The selected model lost 0.0148 nats on 1,250 long games with uneven sampling and 0.0066 on 1,201 with equal sampling. These outcomes are consistent with excessive transfer of context-dependent preferences. They do not establish the mechanism. A fresh experiment could compare a stable response calibration against a rule that requires direct evidence from the new horizon before adapting exploration preferences.

The study concerns one task and two related contexts. It lacks repeatability estimates for the held-out people. The two cohorts differ in stimulus repetition, so transfer performance may also reflect differences between study protocols.
