# Adversarial review of the evaluation in `personal-brain-v2`

Reviewed code: the original commit `849f84e`, unmodified ( committed result files read with `git show HEAD:<file>`). The code under `brain/` and `studies/blind`, `studies/future` is unchanged from HEAD. I regenerated the main numbers. Every MSE in `results/twin_new.json` and `results/taste_new.json` matches HEAD to within 4e-16.

The scripts are in this folder. Run each one from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 python research/audit/<script>.py
```

| Script | What it computes | Saved output |
|---|---|---|
| `baselines.py` | oracle, constant and mean-shift baselines; error decomposition | `baselines.out` |
| `prior_blocks.py`, `prior_bias.py` | prior accuracy by block; permutation tests; how much the prior's quality matters | `prior_bias.out` |
| `metrics.py` | match test on baselines; exact metric; two-way bootstrap; gain per item | `metrics.out` |
| `gender.py` | how much of the taste gain a gender proxy accounts for | `gender.out` |
| `future_check.py` | later-wave subset: local model vs prior vs LLM | `future_check.out` |

All MSEs are on the 1–5 scale, averaged within each person first, at 16 questions, unless stated otherwise.

---

## Summary verdict

- **The headline reduction (0.088 Twin, 0.120 taste) is real.** I found no code-level leakage.
  - The gain does not depend on how good the LLM prior is. It survives with the true population means swapped in.
  - It beats an oracle that knows each target's true mean: Twin 1.2139 vs 1.2527, taste 1.2723 vs 1.3658.
- **What the gain consists of is overstated, and the baselines are weak.**
  - On Twin, about 3/4 of the gain is a per-person level shift (scale use or acquiescence). Two questions already give 53% of it.
  - On taste, 2 questions ("interested in Cars", "interested in Shopping") give 81% of the gain. They act largely as gender proxies. Five of 19 targets supply 62% of the gain.
- **The later-wave study is a null that the README reframes.** Personalization gave no gain (0.00007) on genuinely later, out-of-questionnaire targets. On the LLM-comparison subset the local model lost to its own prior. The README's "Tests of the stronger claim" table reports only the comparison with the LLM.
- **The provenance of the LLM prior cannot be audited.**
  - The prior is close to the true means: r = 0.93–0.98, RMSE 0.16–0.23.
  - The repo is one squashed commit, the "blind" annotation is self-attested, and both datasets are public.
  - The test blocks' near-zero average bias is not statistically suspicious (details in finding 2).

---

## Findings, ranked by severity

### 1. (HIGH) Most of the Twin gain is person-level shift and scale use, not item-specific judgment. The taste gain rests on two near-gender-proxy questions and a few overlapping items. Verdict: **confirmed problem with how the result is presented** (the numbers are correct).

**Claim (README):** "How much can sixteen answers tell us about how one person will judge something unfamiliar?" Planned questions with the selected model reduce MSE 1.3021 → 1.2139 (Twin) and 1.3920 → 1.2723 (taste).

**Evidence: the repo's own `within` metric** (`brain/evaluate.py:52-59`) centers errors within person × domain. From `git show HEAD:results/*_new.json` at budget 16:

| Panel | Prior: mse / within | Selected: mse / within | Gain from level (mse − within) | Gain from within-domain pattern |
|---|---|---|---|---|
| Twin | 1.3021 / 0.9403 | 1.2139 / 0.9199 | 0.0678 (**77%**) | 0.0204 (23%) |
| Taste | 1.3920 / 1.0778 | 1.2723 / 1.0028 | 0.0447 (37%) | 0.0750 (63%) |

**Evidence: global decomposition (`baselines.py`, `decomp`).** Error splits into item bias², person-level mean error², and the remainder.

| Panel | Component | Prior | Selected | Change |
|---|---|---|---|---|
| Twin | person-level | 0.142 | 0.086 | −0.056 (63% of gain) |
| Twin | remainder | 1.106 | 1.073 | −0.034 (38%) |
| Twin | item bias² | 0.0535 | 0.0548 | unchanged |
| Taste | person-level | | | −0.038 (32%) |
| Taste | remainder | | | −0.079 (66%) |

- On both panels the model does **not** correct the prior's per-item level: the mean adjustment per target is about 0.009 Twin and 0.018 taste.
- So the gain is not "fixing the prior's level". It is per-person level (acquiescence or scale use) and, on taste, patterns.

**Evidence: simple baselines (`baselines.py`, `metrics.py`; curves from `git show HEAD:results/curves.csv`):**

| Predictor | Twin | Taste |
|---|---|---|
| Wording prior | 1.3021 | 1.3920 |
| Prior + 0.4 × (person's mean residual on the same 16 planned answers); β = 0.4 chosen on dev people and dev domains | 1.2575 (51% of gain) | 1.3553 (31%) |
| Repo's `style` scale-use predictor, 16 answers | 1.2415 (69%) | 1.3556 |
| **Selected model, 2 questions** | **1.2554 (53%)** | **1.2944 (81%)** |
| Selected model, 16 questions | 1.2139 | 1.2723 |
| Random-order interview (README column) | 1.2406 ≈ `style` | 1.3177 |

- The selected model beats prior+shift at 16 questions by 0.044 [0.030, 0.057] on Twin and 0.083 [0.056, 0.108] on taste. Personal content therefore exists.
- Going from 2 to 16 questions adds only 0.041 (Twin) and 0.022 (taste).

**Evidence: taste concentration and overlap (`metrics.py`).**
- Top 5 of 19 targets carry 62% of the summed per-item gain. Top 10 carry 87%.
- Per-item gain correlates r = 0.86 with the item's largest single |correlation| with a source item (r = 0.62 on Twin).
- The top item, "I enjoy going to large shopping centres", is a near-duplicate of the source item "I am interested in Shopping" (r = 0.67).
- The spending block (7 items) gains 0.19. The movies block gains 0.077.
- The first two planned questions on taste are "Cars" and "Shopping".

**Evidence: gender proxy (`gender.py`).** Gender is excluded from the model, but:
- Replacing each test person's predicted adjustment by its gender-group average keeps 0.0455 of the 0.1198 gain (38%).
- Oracle gender-specific fit-cohort means score MSE 1.2969 vs 1.3658 for pooled means. One demographic bit reaches 74% of the way from the oracle mean (1.3658) to the selected model (1.2723).
- On Twin the top items are semantic restatements: "value FORGIVENESS" ↔ "has a forgiving nature"; carbon tax ↔ "willing to be inconvenienced … environment".

### 2. (HIGH-MEDIUM) The "wording prior" is a near-oracle estimate of the population mean, and its provenance cannot be audited. But the claimed *reduction* does not depend on it. Verdict: **plausible concern for absolute MSE levels and for the LLM comparisons; the reduction claim holds.**

**Evidence: prior vs true fit-cohort means (`prior_blocks.py`, `baselines.py`):**

| Panel | Role | r | RMSE | Mean bias (prior − truth) |
|---|---|---|---|---|
| Twin | source | 0.955 | 0.262 | +0.127 |
| Twin | dev | 0.971 | 0.218 | +0.110 |
| Twin | test | 0.932 | 0.230 | −0.016 |
| Taste | source | 0.802 | 0.408 | +0.188 |
| Taste | dev | 0.979 | 0.175 | +0.126 |
| Taste | test | 0.960 | 0.158 | −0.037 |

For the later-wave follow-up items: r = 0.94, RMSE 0.198 (`future_check.py`).

**MSE consequences:**

| Predictor | Twin | Taste |
|---|---|---|
| Constant (mean of priors) | 1.6440 | 1.7071 |
| Constant 3 | 1.945 | 1.844 |
| Wording prior | 1.3021 | 1.3920 |
| Oracle: true fit-cohort mean (= `known` prior) | 1.2527 | 1.3658 |
| Oracle: test-sample mean (in-sample) | 1.2487 | 1.3545 |

- The prior's item-level knowledge is worth 0.34 (Twin) and 0.32 (taste) of MSE. That is about 4× and 2.7× the personalization gain.
- The prior sits only 0.049 and 0.026 above the oracle.
- Recalibrating the prior on source-item means made it worse (1.3146 and 1.4754). No easy level fix was left on the table.

**Is the test-block near-zero bias suspicious? (`prior_bias.py`)**
- Twin block biases: policy −0.23, minimalism −0.095, individualism +0.026, values +0.085. The test mean is near zero through cancellation, not uniform accuracy.
- Permutation over block assignments:

| Test | Twin p | Taste p |
|---|---|---|
| P(test blocks' signed bias this low), one-sided | 0.014 | 0.067 |
| P(\|bias\| this close to 0) | 0.29 | 0.20 |
| P(absolute error this small) | 0.30 | 0.20 |

- Test priors are not unusually accurate, only differently signed. That pattern is not what post-hoc revision toward the truth would produce.
- On taste the *source* priors are clearly worse (RMSE 0.41) than dev and test priors (0.16–0.18). This fits more effort or knowledge on the "headline" items, but only two test blocks exist, so it is weak evidence.

**Does it matter for the reduction? (`prior_bias.py`).** In the `new` regime with `loading = 0` (Twin), the adjustment does not depend on the prior. Adding the selected model's adjustment to other baselines:

| Baseline the adjustment is added to | Twin gain | Taste gain |
|---|---|---|
| Shipped prior | 0.088 | 0.120 |
| True means | 0.0896 | 0.120 |
| Prior + source/dev-like bias | 0.0905 | 0.119 |

The reduction is robust to prior quality.

**Provenance.**
- The repo is a single squashed commit (`git log`: one commit, 2026-12-13).
- `research/semantic_features.md` and `research/taste_features.md` *self-attest* that annotations were made "without looking at human answers".
- The SHA-256 stored for the CSV only proves the file was unchanged since that same commit. No timestamp or audit trail exists.
- Twin-2K-500 (HF, May 2025) and the Kaggle Young People Survey are public. The Kaggle set has many EDA notebooks that print genre and spending means. Memorized marginals are plausible.
- These priors set the absolute level of every reported MSE. They are also the main competitor in the LLM comparisons (finding 5).

### 3. (MEDIUM) The later-wave "future" study is a null that the top-level README presents only as an LLM-vs-local comparison. Verdict: **confirmed presentation problem.**

From `git show HEAD:studies/future/results.json` and `future_check.py`:

- **All 305 people × 38 later items, 16 answers:** selected 0.9960 vs prior 0.9960. Gain 0.00007 [−0.032, 0.033].
  - The prior is also 0.039 *worse* than the in-sample oracle mean (0.9569).
- **LLM subset, 192 people × 12 items:**

| Predictor | MSE |
|---|---|
| Direct LLM | 0.8927 |
| Wording prior | 0.9243 |
| Local selected model | 0.9573 |

- On that subset the local model is worse than its own prior by 0.033 [−0.071, +0.006].
- The LLM beats the prior by only 0.032 [−0.0005, 0.062].
- The README table "Tests of the stronger claim" gives "0.8927 vs 0.9573". It does not say the local model lost to the zero-answer prior, so the main transfer claim fails to replicate on new targets. `studies/future/README.md` does disclose the 38-item null.

### 4. (MEDIUM) Leakage and selection are clean in code, but the process cannot be audited and test people are reused heavily. Verdict: **no leakage found in code; forking paths is a plausible concern.**

**Code-level checks:**
- `fit()` (`brain/model.py:162-175`) uses only fit-cohort source answers plus the CSV features when `known=False`.
- `tune_proxy` uses fit-cohort source means and the priors (`model.py:65-73`).
- Planning (`design.py`) uses `task.x` and `task.y` (proxy). No target labels reach either.
- Selection (`brain/select.py:49-82`) uses `people("dev")` × `columns("dev")` only.
- Fit, dev and test people are disjoint slices of one permutation (`data.py:70-74`).
- `tests/test_core.py::test_fit_cannot_depend_on_withheld_outcomes` erases all target columns and all test rows, then checks predictions are identical. I ran it: OK.

**Forking paths:**
- `research/protocol.md` says it was "Written after development and model selection, before the main test run … not a public preregistration". It ships in the same commit as the results.
- Hard-coded constants (kernel intercept 0.25, anchor 0.35, noise 2.0/1.0, second-channel weight 0.45, contrast 0.8, `.002` style penalty) have no recorded provenance.
- About 18 study modules call `people("test")` (e.g. `studies/encoders/score.py`, `studies/discovery/run.py`, `studies/reversals/*`, `studies/voices/*`, `studies/psychometrics/*`). Several also score on `columns("test")`.
- The README reports 21 study directories, with no multiplicity control (acknowledged as "exploratory").

**Selection noise:**
- Across the 72 (loading, design, adaptive, method) families on dev, the spread of dev MSE is SD 0.0025 (Twin) and 0.0049 (taste) (`results/development.csv.gz`). That is the same size as the test difference between "selected" and "ridge" (0.0018 on Twin).
- On Twin the chosen "replicate" design produced exactly the same predictions as plain greedy at every budget.
- On taste the dev-chosen "contrast" design lost to greedy on test (1.2723 vs 1.2676).
- The "planned, selected" column therefore does not show that the selection machinery adds value.

### 5. (MEDIUM) The LLM comparisons match on inputs but are small, single-run, and possibly contaminated. Verdict: **mostly fair setup; weak evidence either way.**

**Blind study** (`studies/blind/prompts.py`, `score.py`):
- Both methods get the same 96 test people, the same 12 targets (3 per test block) and the same 16 *random* source answers. This is apples-to-apples on inputs.
- The local model gets its non-planned version here, which is fair because both see the same questions.
- Direct LLM vs local: 1.1904 vs 1.2415, difference 0.051 [0.004, 0.099].
- After both get a common prior level: 1.2176 vs 1.2364, gap 0.019; the LLM's common-prior version minus selected is −0.024 [−0.064, 0.013], which includes 0.
- The local model wins the pattern match: 70.8% vs 56.3%. Wide intervals.

**Caveats:**
- Each LLM arm is 2 (blind) or 4 (future) agent invocations, one run each. The people-only bootstrap ignores run-to-run LLM variance and packet clustering.
- The agents were "fresh agents using this session's default model" inside the development session, which had data access. Their isolation is self-reported.
- Twin-2K-500 was built for LLM digital-twin benchmarking and is public, so contamination is plausible.
- The local model's prior was itself written by an LLM. Both arms lean on LLM knowledge of population marginals.

### 6. (LOW-MEDIUM) The "exact rating" metric is a poor indicator of personalization. Verdict: **confirmed weakness.** The 9-point handling itself is correct.

- **9-point handling is correct.** `measure()` (`evaluate.py:53-54`) uses `scale = (levels−1)/4`. For 9-level items it compares `rint((pred−1)·2)` with `(y−1)·2`, and I verified that y on these items maps to integers 0–8 on the 9-point grid.
- **Exact mixes grids of different difficulty.** Selected exact is 18.4% on the 9-level values items vs 30.9% on 5-level items.
- **Exact is not aligned with MSE** (`metrics.py`):
  - A constant 4 gets 25.2% exact on Twin, beating the prior (23.6%), with MSE 1.85.
  - The oracle per-item mode gets 33.3% (Twin) and 34.1% (taste).
  - The repo's own `no_cohort` (27.2%) and `personal` (26.9%) beat `selected` (26.1%) on Twin exact while having worse MSE.
  - On taste, selected (31.8%) is below the rounded oracle mean (32.5%).
- The README line "Exact ratings rose from 23.6% to 26.1%" is therefore weak evidence.

### 7. (LOW) `fraction_beaten` counts float noise, and the README never mentions the share of people made worse. Verdict: **confirmed (minor).**

- `evaluate.py:126` computes `(gain > 0.).mean()`.
- On Twin `greedy_selected` makes the same predictions as `selected` (MSE equal to 1e-16). Yet HEAD reports `fraction_beaten` 0.122 at 32 questions and 0.170 at 64. The regenerated run reports 0.116 and 0.146.
- Tied methods should report 0 (or 0.5 with tie handling). A tolerance or a three-way helped/tied/hurt split is needed.
- Substantively, 32.1% (Twin) and 31.6% (taste) of test people get *worse* forecasts than the zero-answer prior. The README does not report this.

### 8. (LOW) The bootstrap is correct but conditional on a handful of target blocks. Verdict: **claim holds as stated; generalization to new targets is understated.**

- `interval()` (`evaluate.py:30-40`) draws multinomial weights over people and applies them to per-person differences. This is a paired people bootstrap, correctly done.
- It conditions on the target items. The claim is about *new targets*, yet Twin has 4 test blocks and taste only 2.
- A two-way people × items bootstrap (`metrics.py`) widens the Twin interval from [0.069, 0.108] to [0.058, 0.123] and the taste interval from [0.090, 0.151] to [0.060, 0.187]. Both still exclude 0.
- Twin block gains are consistent (0.081–0.105). Taste's two blocks differ by 2.5× (0.077 vs 0.193).
- Person-first vs cell-level averaging changes nothing material (1.30212 vs 1.30213). Clipping to [1, 5] is applied to all methods alike.

### 9. The `pattern_assignment` (match) test is valid but weak. Verdict: **claim holds.**

- **Construction** (`evaluate.py:62-84`):
  - Greedy pairs are matched on the mean and SD of the 16 observed answers.
  - True differences are centered within domain.
  - The test takes the sign of their dot product with the predicted differences.
- **Level-only baselines score at chance, as designed** (`metrics.py`):

| Baseline | Twin | Taste |
|---|---|---|
| Prior + shift | 50.2% | 50.4% |
| `style` | 53.7% | 45.6% |
| Extremity × (prior − 3) | 50.0% | 54.8% |
| Random noise | 52.4% | 53.6% |

- Signed-feature transfer alone (`transfer_signed`) scores 69.9% and 72.8%, close to selected (72.5% and 73.6%).
- So the test is not inflated by pairing, and it complements finding 1: within-domain pattern information exists.
- It is a sign test over about 62 (Twin) or 19 (taste) items on 229 or 125 pairs. It says nothing about magnitude: the within-domain MSE gain on Twin is only 0.020.

### 10. Other observations

- **Value of target labels:** the `known` regime (target labels from the fit cohort) reaches 1.0798 (Twin) and 1.1685 (taste). The `new` regime captures 0.088 of the 0.222 (Twin) and 0.120 of the 0.224 (taste) gain available from the `new` prior to the `known` selected model.
- **Planned vs random questions:** worth 0.027 (Twin) and 0.045 (taste) at 16 questions. On Twin, the random-order interview (1.2406) equals the scale-use-only predictor (1.2415).
- **README "Original portable model" numbers** (1.2371 / 1.3224) are also evaluated on the same test people and targets.

---

## What a fair benchmark should report

Hold the people (test split), targets, questions and answer budget the same for every predictor. Report MSE (person-first), the person × domain `within` MSE, and the paired gain with two-way (people × items) bootstrap intervals. Any new model must beat **every** row below on held-out targets:

1. **Population level**
   - a. Global constant (fit-cohort grand mean of source answers).
   - b. Wording prior (LLM).
   - c. **Oracle true fit-cohort target mean.** This is the ceiling for level-only prediction. Report the gap from the prior to it as "prior quality".
   - d. A second independently produced LLM prior, to measure prior variance and contamination sensitivity.
2. **Person level, no item-specific content**
   - e. Prior + β × (person's mean residual on the asked items), β tuned on dev.
   - f. The repo's `style` (mean, SD, extremity).
   - g. The selected model with **2** questions.
   - Report how much of the gain survives person × domain centering (the `within` metric).
3. **Demographic proxy**
   - h. Prior + gender, age and education offsets. These need target labels, so report them as an oracle diagnostic, or as a legitimate baseline if demographics count as a question.
4. **Content**
   - i. Same-question random order.
   - j. `transfer:signed` (feature projection without the extra channels).
   - k. Nearest-single-source-item regression. This guards against near-duplicate items.
   - l. A leave-one-block-out analysis that removes targets whose best source |r| exceeds 0.5.
5. **External**
   - m. Direct LLM prediction from the same answers, repeated over at least 5 independent runs (and models), with run-level variance reported.
   - n. The local model with the LLM's per-item means swapped in (common-level comparison).
6. **Generalization**
   - o. Report the later-wave targets (`studies/future`) alongside the headline.
   - p. Report the share of people helped, tied and hurt, with a tolerance.
   - q. Drop "exact" as evidence, or compare it against the oracle per-item mode and a rounded-mean baseline.
   - r. Freeze and timestamp annotations and the protocol before the test run, for example with a signed tag or a public preregistration, and stop scoring exploratory studies on the headline test people.
