# When the model's first reading of someone is wrong

**The language model found a signal about values in three descriptions of the self. We have weak evidence that a special interview is required to improve it.** An empirical update with four answers lowered relative-priority error by 1.93% [0.75%, 3.13%] versus the initial reading. The fixed four-question interview did about as well. The [decision record](correction_plan.md) set a 5% goal. The method fell short.

## Do different self-descriptions carry different information?

All 2,058 people in [Twin-2K-500](../../research/methods.md) were asked to describe who they aspired to be, who they ought to be and who they actually were. These unique text columns end in `_TEXT`. The same numbers without that suffix identify unrelated reasoning questions. The 458 test respondents used a median of 113 words in total. These prompts elicit personal distinctions but do not measure behavior or the causal effect of a change. Three essays could require more time than many numerical ratings.

The [first plan](plan.md) sets two possible criteria for a major change of direction. Three descriptions should beat 68 numerical answers on both target groups, or adding them to the questionnaire should reduce the remaining profile error by at least 5% on both. Neither was met. We predicted all ten work self-descriptions and twelve value ratings (every other item in survey order). We average squared errors after subtracting each person's mean error within the block. This measures whether their relative priorities are right, without credit for getting their overall level right. Missing ratings are excluded within person. Five work ratings and nine value ratings were missing in the test group.

| Input and estimator | Work profile MSE | Values profile MSE |
|---|---:|---:|
| Wording prior | .790 | .860 |
| Original 16 prompts | .789 | .844 |
| All 68 source answers | .785 | .827 |
| Writing style and length | .793 | .854 |
| Three texts averaged | .809 | .859 |
| Shared theme and two role contrasts | .803 | .858 |
| Role contrasts interacting with shared theme | .801 | .856 |
| 68 answers plus novel information from writing | .791 | .831 |
| Same, with a matched person's writing contribution | .790 | .832 |

The local learner [represents](../../brain/narrative.py) each essay with frozen MiniLM sentence embeddings. Long essays are split into windows before pooling. Form three coordinates in embedding space by summing all three responses, subtracting obligations from ideals, and subtracting both from twice the actual description. The latter two are orthogonal differences over roles. A product kernel allows a gap to have different implications depending on the shared theme. The combined method uses the leave-one-out residuals of both the projected answers and the writing features after predicting each from the 68 ratings. This tests for additional signal and reduces the opportunity to count similar evidence twice. Leave-one-out is conditional on common reference scaling and projection.

We used only the 1,300 fitting people for mapping writing to behavior. Their source and development answers were projected to the target wording via the [signed features](../../research/semantic_features.md). Penalty selection used the 300 development people and 65 development items, projecting from source items only. The new target questions have no training responses. The [results](results.json) also include a separate benchmark with target answers from the 1,300 fitting people. Even there the questionnaire won. This leaves substantial room for a stronger language encoder or a better form of evidence.

## Does a stronger reader of the same essays help?

Four fresh GPT-6-family agents each received a disjoint portion of the 170-person [direct comparison](../reversals/README.md) group. Each saw the three essays and target wording, with no numerical history or outcomes. Within each pair of people matched on 68 ratings, use the centered predictions to assign the two rating profiles to their owners. The pairing procedure greedily selects disjoint neighbors in a fixed random visit order. Even across all 458 participants the median matched root mean squared distance was .98 standard deviations per item, versus 1.39 for arbitrary pairs. These people are only approximately similar.

| Predictor on 170 people | Work MSE | Values MSE | Work assignment | Values assignment |
|---|---:|---:|---:|---:|
| Local 68 ratings | .789 | .786 | 57.6% | 71.8% |
| Local essay interactions | .790 | .807 | 54.1% | 55.3% |
| Direct reading of three essays | .783 | .763 | 56.5% | 74.1% |
| Direct reading, swapped between neighbors | .826 | .894 | — | — |

For values the direct model beat the local essay estimator by .044 [.010, .076] but its gain over 68 ratings, .023 [−.021, .067], was uncertain. On work, direct forecasts from 16 numerical answers in the earlier challenge scored .750. The two prompting tasks included different additional targets. This is an exploratory comparison. A correct match can reflect repeated vocabulary or known associations between traits and values. It cannot establish access to a person's implicit principles.

## Can a few answers correct a reading of the essays?

For the other 288 people, six independent model sessions received the writing and the wording of twelve value targets plus sixteen possible probes. They predicted all 28 ratings without access to the person's numerical responses. Their initial value profiles matched **93 of 144** disjoint pairs, 64.6% [56.3%, 72.2%]. We chose values after seeing the first study. These respondents were new to direct essay prediction but have been used for other evaluation tasks. The effects are conditional on these items, splits, language-model calls and public data. The exact model snapshot and any pretraining exposure are unknown.

The [correction mechanism](../../brain/correction.py) models how an answer that contradicts the reading might change a new judgment.

1. Represent each of 1,300 reference people by their observed probe ratings and an estimate of their relative priorities from responses in other topics. No reference value labels enter this estimate.
2. Find a probability distribution over those people whose mean ratings approximate the language model's sixteen expectations. Minimize relative entropy to uniform with a soft constraint on standardized moments. The dual objective uses a .35 quadratic penalty. This preserves multiple possible patterns behind the same expected ratings.
3. Predict all five possible answers to every unused question. The channel places .35 weight on each reference person's answer and .65 on the smoothed population frequencies. These are modeling choices. Select the question with the largest expected reduction in variance of the projected priority profile. Condition the weights on the one real answer observed and repeat.
4. Only add the **change** in implied priorities to the language model's starting forecast. A separate control starts the weights at uniform while using exactly the same observations. Other controls use a fixed ordering from initial population gains, ordinary linear updating of surprises, and sixteen shared random orders. Random scores average errors over those orders.

| Additional ratings | Error after updating | Fixed order | Random order | Uniform start on chosen path | Gain over writing alone |
|---|---:|---:|---:|---:|---:|
| 0 | .8344 | .8344 | .8344 | .8344 | — |
| 4, primary | .8183 | .8191 | .8258 | .8181 | 1.93% |
| 8 | .8108 | .8259 | .8212 | .8136 | 2.83% |
| 16 | .8243 | .8243 | .8243 | .8275 | 1.21% |

At four answers the reduction versus the 68-rating local estimator was .0322 [.0054, .0587]. The reductions against the fixed schedule and uniform-start control were .00087 [−.00463, .00624] and −.00013 [−.00418, .00369]. The eight-question result was better than fixed and random, but secondary. After all sixteen answers, order cannot matter because the likelihood factors multiply. The median effective number of reference profiles shrank from 156 at four answers to 57 at eight and 14 at sixteen. Excess concentration could explain the deterioration. This mechanism has no calibrated posterior coverage guarantee.

Four answers changed **208 strict predictions to their opposite** on questions where the human expressed a strict preference. Of these 117 improved and 91 worsened. The rate of recovering departures from the early reference mean increased from 28.8% to 30.2%. At sixteen, 271 of 570 such flips helped. These counts share people and items and exclude ties. Broad success at correcting personal exceptions remains unproven. [All outcomes and paired intervals](correction.json) use 3,000 participant bootstrap resamples, resampling pairs for matched assignment and swap differences. No multiple comparison correction.

## Does the learner add anything beyond a second look by a language model?

After seeing the first correction results we gave fresh agents each person's three descriptions, the initial twelve forecasts and the **same four answers** selected by the interview. Six batches of 48, each scored on real withheld value responses. [Direct revision](revision.json) reduced profile MSE to .8042 versus .8183 for the proposed update, a reduction of .0141 [.0052, .0231]. The model had the extra resource of a second inference pass. Rounding the local update to the same two decimals changed its error by less than .00002. The direct revision recovered only 29.0% of departures from the reference order. It improved mean error more than recovery of exceptions.

We then repeated that prompting protocol with four uniformly sampled questions per person, seed 71124. With this [randomized control](randomized.json) profile MSE was .8127, versus .8042 on the selected questions. The gain .00856 [−.00270, .01984] is inconclusive. Both direct methods matched exactly 105 of 144 pairs. The improvement over the 68-answer local estimator was .0463 [.0200, .0716], about 5.4%. That bundles different evidence, compute and estimation methods. The gain over the initial language model was only 3.6%. These tests provide no clear evidence for a proprietary advantage in question selection. There was one random assignment and one set of forecasts per condition. Bootstrap intervals do not account for model sampling, the batch allocation or selection among studies. No randomized comparison of actual interview experiences took place.

The [creative idea study](../ideas/README.md) goes further from the source topic. Shifting the meaning of the essays by role had no clear benefit for predicting which new ideas people judged more creative. Improving predictions of self-reports does not by itself establish a general model of discernment.

## Reproduce the analysis

From the checkout, use the root requirements for the last three commands. The full narrative training run also requires the optional local encoder. `encode` downloads the pinned MiniLM export once and creates an ignored cache containing representations of the writing. Keep this cache private. CPU inference can take several minutes. Forecasts in the CSV files are archived model outputs. Regenerating them would require separate language-model calls. Never treat those predictions as human data.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install onnxruntime==1.23.2 tokenizers==0.22.2
python -m studies.voices.encode
python -m studies.voices.run
python -m studies.voices.correct
python -m studies.voices.revision
python -m studies.voices.randomized
```

The packet generators are separate from replay. They write private human responses to permission-restricted temporary files and are unnecessary for scoring. The study used internal blind model sessions for forecasting. Source data may have been visible in pretraining, and the precise serving snapshot is unavailable. Forecasts for ancillary questions used to select probes are hypotheses about those answers. None are outcomes used to substantiate the results.
