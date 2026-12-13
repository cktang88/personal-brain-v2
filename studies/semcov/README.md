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
python -m studies.semcov.elicit    # optional: re-ask the language model (needs OPENROUTER_API_KEY)
```
