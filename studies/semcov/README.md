# Calibrated semantic covariance

**Can a frontier model's knowledge of how questions relate, corrected with human data, learn how one person generalizes from a few answers? Yes, modestly.** On held-out topics it beat the selected local model on Twin-2K-500 and tied it on the Young People Survey. Most of its gain is in item-specific judgment, the part the [audit](../../research/audit/README.md) found weakest.

## Idea

A person's answers to different questions co-vary because the questions draw on shared values, traits and response habits. If the correlation between every interview question and every new question were known, prediction would be exact Gaussian conditioning. The [oracle](develop.py) that uses the true correlations scores 1.130 on Twin dev blocks, against 1.240 for the local model, so this structure is where the headroom is.

The method in [`brain/relate.py`](../../brain/relate.py) has three parts:

1. **Language-model relational priors.** Claude Haiku 5.5 reads question wording in pairs and estimates the correlation between answers among adults ([elicit.py](elicit.py)). It never sees a person's answers. The cost grows with the number of questions, not people: about $0.17 for both panels per pass.
2. **Human calibration.** On questions outside the targets (the development blocks), the true correlations with the interview questions are measured in the 1,300 or 610 reference people. A three-weight map is learned from two sources, the language model's estimate and the local model's own wording-feature correlation, to the true correlation. A second map is learned from the wording prior to each question's spread. This also corrects the uniform positive correlation that a general agreement habit adds to every pair.
3. **Exact person inference.** Correlations among the interview questions, their means and their SDs come from the reference cohort. A person is predicted by conditioning on whichever questions they answered. The same covariance chooses the next question by expected variance reduction.

## Results

The test people, test topics and 16 planned questions are the same as the local model's ([results.json](results.json)). All settings, including the blend weight and the baselines' β, were chosen on development people and blocks. The test set was scored once. MSE is on a 1–5 scale, averaged within each person first. `Within` removes each person's level within each topic.

| Twin-2K-500 (458 × 62) | MSE | Within | Gain vs selected [people] [people × items] | People better / worse |
|---|---:|---:|---|---|
| Wording prior | 1.3021 | 0.9403 | | |
| Prior + β × person shift | 1.2604 | 0.9403 | | |
| Selected, 2 questions | 1.2554 | 0.9264 | | |
| Selected local model | 1.2139 | 0.9199 | | |
| **Semantic covariance** | **1.2027** | **0.9005** | +0.0112 [+0.0017, +0.0209] [−0.0026, +0.0261] | 58% / 42% |

| Young People Survey (250 × 19) | MSE | Within | Gain vs selected [people] [people × items] | People better / worse |
|---|---:|---:|---|---|
| Wording prior | 1.3920 | 1.0778 | | |
| Prior + β × person shift | 1.3535 | 1.0776 | | |
| Selected, 2 questions | 1.2944 | 1.0174 | | |
| Selected local model | 1.2723 | 1.0028 | | |
| Semantic covariance | 1.2693 | 1.0000 | +0.0030 [−0.0028, +0.0088] [−0.0059, +0.0118] | 53% / 47% |
| Blend (weight 0.6, set on dev) | 1.2690 | 1.0000 | +0.0032 [−0.0003, +0.0067] | 55% / 45% |

- **Item-specific judgment.** The local model reduced Twin's within-topic error from the prior by 0.020. Semantic covariance reduced it by 0.040.
- **Sample efficiency.** On Twin the method is ahead at every budget from 2 to 32 questions: 1.2522 vs 1.2554 at 2, 1.2067 vs 1.2256 at 8, 1.2022 vs 1.2087 at 32. At 64 the local model wins, 1.2125 vs 1.2183. On taste it is behind at 2 and 4 questions and ahead from 8 on. Its own question plan scores 1.2580 at 16, but that choice was not made on dev, so it isn't the headline.
- **The development estimate was optimistic.** On dev blocks the Twin gain was about 0.04, but on test it is 0.011. The interval that also resamples target questions includes zero on both panels.
- **Calibrated correlation accuracy on test targets** is r = 0.77 (Twin) and 0.73 (taste). An oracle with the true correlations shows a large gap remains, so better relation estimates are the main lever.

## How people answer: identity questions and an own question plan

A respondent first understands the question, then recalls what is relevant, forms a judgment and maps it onto the scale. Two parts of that process can be modelled:

- **Response style** (scale use). Some people use the ends of the scale and some agree with everything. In-sample, an extremity coefficient was large (0.50 on Twin, 0.37 on taste). A mapping layer fitted on one set of blocks did not transfer to others: Twin dev MSE went from 1.1775 to 1.1800 and taste from 1.4318 to 1.4403. It was dropped. The per-person level that style produces is already captured by conditioning.
- **Judgment from identity.** Many attitudes are answered from who someone is, rather than reasoned item by item: party, ideology, age, sex, religion. These are ordinary multiple-choice questions in both panels ([`brain/identity.py`](../../brain/identity.py)). The language model estimates their correlations with every question from wording alone ([elicit_identity.py](elicit_identity.py), [elicit_sources.py](elicit_sources.py)), and the planner can spend interview questions on them.

The decomposition of the policy block shows why item-level structure matters. Person × item variance is 0.875, against 0.293 for the person's overall level. Whether someone supports a particular policy is mostly item-specific, and partisanship is the strongest single predictor of item-specific positions.

**Development: every non-test block held out in turn** ([crossval.py](crossval.py), [crossval_dev.json](crossval_dev.json)). The interview pool is the source questions outside the held-out block. Calibration uses the other non-test blocks. Only development people are scored. Mean MSE over held-out blocks:

| Panel, budget | Selected local model | Semantic covariance, local order | Own plan | Own plan + identity |
|---|---:|---:|---:|---:|
| Twin, 4 | 1.3728 | 1.3525 | 1.3233 | **1.3169** |
| Twin, 8 | 1.3597 | 1.3298 | 1.3134 | **1.3097** |
| Twin, 16 | 1.3485 | 1.3115 | 1.3117 | **1.3038** |
| Taste, 4 | 1.6029 | 1.5943 | 1.5717 | **1.5620** |
| Taste, 8 | 1.5946 | 1.5809 | 1.5594 | **1.5517** |
| Taste, 16 | 1.5565 | 1.5513 | 1.5415 | **1.5336** |

The identity planner was best at every budget on both panels, so it was chosen before the test was run. Its largest gain was on the green block (1.348 → 1.252 at 16 questions; it asked ideology, party and age). The prediction recorded before testing was that identity questions would help most on the Twin values and policy blocks.

**Test, scored once** ([crossval_test.json](crossval_test.json)). Test people and test blocks. The interview pool is all source questions plus identity questions. Calibration uses all development blocks. The selected local model uses its own question order, as in the main benchmark.

| Twin-2K-500 (458 × 62) | MSE | Within | Gain vs selected [people] [people × items] | People better / worse | Identity asked |
|---|---:|---:|---|---|---|
| Wording prior | 1.3021 | 0.9403 | | | |
| Selected local model, 4 | 1.2317 | 0.9166 | | | |
| **Identity planner, 4** | **1.1993** | **0.8873** | +0.032 [+0.022, +0.044] [+0.009, +0.059] | 60% / 40% | party |
| Selected local model, 8 | 1.2256 | 0.9207 | | | |
| **Identity planner, 8** | **1.1854** | **0.8856** | +0.040 [+0.027, +0.054] [+0.016, +0.066] | 64% / 36% | party |
| Selected local model, 16 | 1.2139 | 0.9199 | | | |
| **Identity planner, 16** | **1.1683** | **0.8778** | +0.046 [+0.033, +0.058] [+0.019, +0.075] | 67% / 33% | party, ideology |

| Young People Survey (250 × 19) | MSE | Within | Gain vs selected [people] [people × items] | People better / worse |
|---|---:|---:|---|---|
| Wording prior | 1.3920 | 1.0778 | | |
| Selected local model, 16 | 1.2723 | 1.0028 | | |
| Identity planner, 16 | 1.2642 | 1.0014 | +0.008 [−0.006, +0.022] [−0.024, +0.039] | 55% / 45% |
| Likert-only own plan, 16 (not chosen) | 1.2611 | 1.0004 | | |

- **On Twin, the gain is three to four times the one from semantic covariance alone, and it holds when questions are resampled too.** At 16 questions the model beats the selected model by 0.046. That is 52% of the selected model's whole gain over the wording prior (0.088). Four planned questions beat the selected model's 16.
- **The gain is item-specific judgment, not level.** The within-topic error falls from 0.9199 to 0.8778. The selected model's within-topic gain over the prior was 0.020; this is 0.062.
- **Policy carries it.** Policy MSE goes from 1.617 to 1.437. Values improves slightly (1.081 → 1.045), mostly from the own plan rather than identity. Minimalism gets worse (1.382 → 1.402), and individualism is flat. The pre-stated prediction held for policy and not clearly for values.
- **Taste: no detectable gain.** Its identity questions (sex, age, education, upbringing) mostly predict which interests someone has, and the test blocks (movies, spending) have little of that structure. Both intervals include zero.
- **What this is and isn't.** The interview asks different questions; party affiliation is one of them. The selected local model cannot use non-Likert questions, so part of the gain is the richer question set. No target answers are used in the "new" regime. The link from party to each policy item comes from the language model reading wording, calibrated on other blocks.

## What did not help (development only)

- Projecting the estimates onto the reference cohort's leading factors: no gain on Twin, small on taste (kept, rank 10).
- Per-interview-question calibration: worse.
- A second sampled pass agreed with the first at r = 0.94. Averaging the two helped slightly.
- A learned map from wording features alone to correlations, without the language model: worse than the local model.

## Not done

- **Stronger models for the relation estimates.** Sonnet-class estimates cost about $3.50 for both panels.
- **A test-set comparison with direct per-person language-model prediction.** It is implemented in [`studies/simulator`](../simulator/run.py). On 40 Twin dev people, Sonnet 5.5 given each person's answers scored 1.202 vs 1.271 for the local model. Both of these are waiting on API credit.

## Reproduce

```sh
python -m studies.semcov.run       # offline: uses the frozen links_*.json
python -m studies.semcov.crossval dev    # leave-one-block-out on non-test blocks
python -m studies.semcov.crossval test   # one scoring pass on the test set
python -m studies.semcov.elicit    # optional: re-ask the language model (needs OPENROUTER_API_KEY)
```
