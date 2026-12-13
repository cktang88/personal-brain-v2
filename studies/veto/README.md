# Does this person have an exception to a moral rule?

A rule model ranked more pairs correctly than the earlier Gaussian mixture, but its **population prior with zero personal answers ranked even more pairs correctly**. Eight answers helped relative to someone else's interview. The estimated improvement over the model's own prior was uncertain. A superior population rule can look like superior personal reasoning.

## A falsifiable version

[Veto rules](rules.py) accept controlled English over three observed vignette properties. An example is `Veto if harm is intended unless there is contact`. It switches the response to the person's lower level when intention is present, except when contact overrides it. The grammar also permits disjunction, omission and harm foreseen only. These are competing hypotheses, including deliberately counterintuitive ones. No participant supplied these explanations. The code never executes arbitrary strings.

```python
from studies.veto.rules import execute
rule = "Veto if there is contact unless harm is intended"
assert execute(rule, action=1, contact=1, intent=0) == 1
assert execute(rule, action=1, contact=1, intent=1) == 0
```

For the compensatory control, each of two clauses contributes half the penalty, with an exception contributing its complement. Single clauses are unchanged. Penalties are rescaled across the six feasible inputs. Removing duplicate functions yields 16 binary rules, 13 additive profiles and 23 distinct profiles in their union. This tests a family of representations. The parameter counts differ and the inputs are binary, so a discontinuity in human cognition cannot be identified. This implementation needs explicit attribute coding for a new vignette.

The generative model places a discrete population distribution over profiles, higher and lower ratings on the 1–7 scale, and three noise scales. It also includes constant profiles. An observed rating has probability proportional to exp(−absolute distance to ideal rating / scale) on the seven options, mixed with 8% uniform noise. A veto is absolute within a latent program. Individual observations can contradict it. Each outer fold estimates mixture weights by EM with a symmetric Dirichlet penalty equivalent to five total pseudo-counts. A new participant's answers update the odds of each complete program and rating style. Prediction integrates over that posterior. Conditional independence ignores shared story effects and the model allows only one latent profile per person. Ambiguous histories can retain conflicting explanations.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m studies.veto.experiment
python -m unittest studies.veto.test_veto -v
```

This [exploratory comparison](experiment.py) reuses the [Cushman et al. real data, validation and public-panel split](../trolley/README.md). Each fold omits one of 12 entire stories from fitting for everyone. Training uses 235 people. The same eight random answers from each of 96 other people go to each personalized predictor. The 64 repeated interviews per story share outcomes. The second regime excludes all target treatment combinations from the eight prompts. The reference group can still supply analogous examples. The tests check agreement with the original direct ridge and Gaussian results to ten decimal places.

The RBF regression kernel uses squared distance between eight-answer histories and predicts each training person's average rating by treatment. Its width and penalty use nested validation on 170 fitting and 65 development people, excluding the outer story. We reused the prior study's Gaussian mixture with a likelihood over response styles, its single Gaussian covariance estimator and direct ridge. The Gaussian benchmarks were tuned across several budgets. RBF tuning targets eight answers. The executable programs use fixed emission settings. These families differ in several ways beyond the likelihood, including whether exact source-item identities matter.

## Results

Lower MSE means more accurate **within-story differences** on the 1–7 scale. Order accuracy pools 1,385 strict human comparisons and gives predicted ties half credit. Each column averages over interview draws. The right columns omit target treatment combinations from the interview.

| Predictor | MSE | Order | Excluded MSE | Excluded order |
|---|---:|---:|---:|---:|
| Population treatment means | 2.925 | 75.38% | 2.925 | 75.38% |
| Direct ridge | 2.762 | 75.86% | 2.811 | 75.55% |
| RBF kernel ridge | 2.757 | 75.86% | 2.806 | 75.56% |
| Single Gaussian | 2.743 | 75.70% | 2.775 | 75.35% |
| Gaussian mixture | **2.721** | 75.44% | **2.760** | 74.81% |
| Additive profiles | 3.039 | 75.12% | 3.201 | 73.81% |
| Vetoes | 2.935 | 76.67% | 2.859 | 77.29% |
| Both families | 2.917 | 76.88% | 2.848 | 77.36% |
| Both, matched wrong person | 3.164 | 75.88% | 3.016 | 76.85% |
| Both, zero personal answers | 2.944 | **77.62%** | 2.944 | **77.62%** |

With ordinary random histories, combining both families improved ordering over the Gaussian mixture by 1.44 percentage points (paired 95% participant interval 0.13 to 2.90). Resampling stories as well widened this to −1.52 to 4.37. Relative to the combined model's own prior, its ordering change was −0.74 points (−1.75 to 0.31). Its MSE increased by 0.195 (0.068 to 0.327) relative to the Gaussian mixture. Relative to a different person's profile matched on interview mean and spread, its MSE decreased by 0.247 (0.124 to 0.400). Wrong-person matching couples participants and is held fixed in the bootstrap.

**When forecasts conflict.** Among strict human comparisons on which veto-only and Gaussian mixture models gave opposite rankings, the veto model was correct 54.6% of the time (49.7 to 59.7%). Excluding target treatment combinations from the interview raised this to 58.6% (52.9 to 64.4%). The subsets are model-dependent and include repeated replays of the same outcomes.

**When a veto seems clear.** Consider an interview in which at least three intentional-harm examples appeared, all received scores ≤3, and at least two other cases received scores ≥5. Among new intentional-harm examples after such histories, 570 of 2,126 replayed ratings were ≥5, or 26.8% (20.1 to 35.7%). Only 52 distinct people contributed. This is a descriptive check on inferring an absolute veto from a short history. The reversals could reflect omitted context, inconsistency or measurement error.

[Results and intervals](results.json) use 5,000 paired bootstrap draws conditional on model fitting and interview draws. Intervals resample participants unless noted. There is no correction for searching across analyses. These stories all come from one task, and the held-out people have appeared in previous analyses. A test of genuine personal vetoes would need new participants, negotiated tradeoffs over a graded attribute, withheld exceptions and repeated independent stories.
