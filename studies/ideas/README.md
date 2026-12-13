# Can a person's writing predict what they find creative?

**Personalizing the use of the rating scale helped. Predicting which new ideas a person would prefer to others remained difficult.** Given four ratings, a simple model of rating level and spread scored 1.024 mean squared error on new ideas. Letting people weight specific creative cues differently scored 1.029. Treating their self-descriptions as evidence about those weights scored 1.028. None of these differences is persuasive.

## A real, later evaluation task

In the [Twin-2K-500 Mega Study](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500-Mega-Study/tree/0401b715a341ac4b5f98b4424b4aecf9d29570d0/.dat/idea_evaluation/raw_data), 1,174 different people each judged 20 randomly selected ideas for an app to help smartphone users be healthier. Each person saw only one source, 200 human-authored or 200 AI-generated candidates. Disclosure varied across three experimental conditions. **Every outcome is a human rating** ranging from 1 (very uncreative) to 5 (very creative). A respondent was never asked to compare AI and human authorship directly.

[The loader](data.py) matches the survey's actual export tags to the loop text, verifies the two banks are identical across disclosures, checks each respondent supplied 20 ratings in exactly one arm, and joins people by ID. In particular the human baseline question is internally QID7 but exports to Q11. The six survey blocks give 400 distinct texts. We grouped together connected components of ideas sharing normalized MiniLM cosine above .90, across both sources. Some similar ideas remain on different sides of this split.

- **People.** Of the original [Twin splits](../../research/methods.md), 763 fitting, 164 development and 247 test people returned. The fitting participants supply the reference population. No labels from test participants enter that fit.
- **Ideas.** Initially 191 for fitting and 81 for development. After validation, all 272 were available to refit, still using only fitting people. All 128 target ideas were withheld from every fitting and development step. We used only text to group ideas for splitting, without rating labels.
- **Personal evidence.** For each person, randomly order their available ratings in the support bank. Reveal zero, four or eight of them, then predict all of that person's ratings from the held-out bank. Retain people with at least eight support ratings and two held-out ratings. This leaves 123 development people and **245 test people with 1,615 held-out ratings**, including 112 people judging human-authored and 133 judging AI-generated ideas. The replay order is a randomized partition. Evidence about actual order effects is unavailable. Earlier survey answers and writing, when used, are additional observations outside this count.

## What the measurements mean

For each person, calculate the sample variance of prediction errors across their held-out ideas. Algebraically this equals half the average squared error on differences between all pairs. A constant rating shift cancels, so a model cannot improve this score by predicting generosity alone. Weight each person equally. We also measure ordinary rating MSE and pooled ordering accuracy over the 3,148 pairs with strict human judgments. Predicted ties get half credit. Point predictions are unbounded to preserve the decomposition of shift and relative judgment. Some lie slightly outside 1–5.

| Predictor | Relative error, 0 rated | 4 rated | 8 rated | Rating MSE, 4 rated | Strict order, 4 rated |
|---|---:|---:|---:|---:|---:|
| Constant within disclosure and source | 1.0068 | 1.0068 | 1.0068 | 1.439 | 50.0% |
| Language-model text prior | 0.9312 | 0.9312 | 0.9312 | 1.473 | 62.4% |
| Learned content | 0.8940 | 0.8940 | 0.8940 | 1.340 | 62.5% |
| Personal intercept only | 0.8940 | 0.8940 | 0.8940 | 1.030 | 62.5% |
| Intercept and scale, separately fitted | 0.8940 | 0.8911 | 0.8809 | 1.024 | 62.5% |
| Equal variance for each personal cue | 0.8940 | 0.8778 | 0.8711 | 1.023 | 61.4% |
| Learned variance by cue | 0.8940 | 0.8893 | 0.8779 | 1.029 | 61.3% |
| Same, plus 68 earlier survey answers | 0.8925 | 0.8882 | 0.8769 | 1.027 | 61.2% |
| Same, plus three essays averaged | 0.8907 | 0.8870 | 0.8757 | 1.026 | 61.7% |
| Same, plus essay average and role contrasts | 0.8936 | 0.8890 | 0.8776 | 1.028 | 61.2% |
| Same, plus both survey and role-specific writing | 0.8932 | 0.8887 | 0.8773 | 1.028 | 61.1% |

The [analysis plan](plan.md) named the four-rating relative score as primary. The original style component collapsed to zero slope variance when fitted alongside the other cues. We therefore added the separate two-component scale-use model after seeing the initial results. Compared with that stronger control, the learned cue model reduced relative error by 0.0018 [−0.0275, 0.0347]. The equal-variance version reduced it by 0.0133 [−0.0137, 0.0447].

Adding 68 survey answers to the cue model reduced error by 0.00105 [0.00025, 0.00186]. Adding information about the essay roles to the averaged essays **increased** relative error by 0.0020 [−0.0023, 0.0064]. Even when the role-specific learner was supplied with another matched participant's writing, but kept its own four ratings, its error increased by only 0.00016 [−0.00087, 0.00117]. With eight ratings, replacing the entire cue model's personal state with another's increased error by 0.0903 [0.0420, 0.1469]. Since the improvement over separately fitted scale use at eight was only 0.0030 [−0.0307, 0.0369], a swap penalty alone overstates the demonstrated gain.

All intervals are 95% percentiles from 3,000 paired participant bootstrap replicates conditional on the fixed people used in training, target banks, replay order and matches. Swaps use a minimum-distance permutation within each arm on the mean and standard deviation of the support ratings. At zero answers the swap is randomized within arm. Matching couples participants, so its interval is descriptive. No multiplicity adjustments. These exploratory results cannot rule out benefits from better text interpretation, a different domain, more creative cues or a study with repeated judgments per idea.

## Model and reproducibility

[The experiment](experiment.py) fits a content model to within-rater deviations using frozen MiniLM vectors, log length and a blind model agent's [seven cues and prior](cues.md). The agent read only the 400 idea texts, produced [the annotation table](cue.csv), and had no rating access. We recover six intercepts from training residuals. In the personal model, a random slope on the content prediction represents scale use. Additional random slopes represent the cues, length, text prior and eight principal directions of idea text. For each pair of ideas seen by a reference participant, model the squared difference in content residuals as twice the noise variance plus a nonnegative weighted sum of squared differences in these features. Fit by nonnegative least squares, assuming independent slopes. Estimate the personal intercept variance from the variance of the training mean residuals, allowing for measurement noise.

We test whether earlier self-description features predict which direction a person's slopes will shift. We fit ridge on the products of within-person centered idea features and person features. The 68 ratings are summarized by 16 principal components. The three earlier essays supply 16 components of the mean embedding, plus eight each for ideal minus ought and actual minus the midpoint of ideal and ought. [The local text encoder](../voices/encode.py) keeps long responses in windows. Principal directions, scales and models are estimated only on the fitting people or fitting ideas. These interactions supply a prior mean for the slopes. Regularized linear conditioning updates the slopes and intercept with the person's actual revealed idea judgments. Negative predictions about a specific role contrast are limited to this representation. The observed differences among self-descriptions need not correspond to the person's own causal criteria for judging apps.

The content ridge and profile penalties were chosen by four-answer target performance on development people and ideas. Several selected penalties were at the high end of the grid. This favors heavy shrinkage, and no transferable signal is a plausible explanation. [Full split indices for ideas, tuning, scores and paired differences](results.json).

Run from the repository root, installing the optional dependencies if the local essay cache is absent. The model files, data and essay vectors stay in the ignored data folder. Only item vectors, annotations and aggregate results are included.

```sh
python -m pip install onnxruntime==1.23.2 tokenizers==0.22.2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m studies.voices.encode
python -m studies.ideas.experiment
python -m unittest studies.ideas.test_ideas -v
```

Use `python -m studies.ideas.data` to rebuild the optional frozen item vectors.
