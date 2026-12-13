# Can nonlinear models recover the missing transfer?

The Gaussian model made a consequential mistake on one of four objects. **Changing the model reduced this mistake, but the evidence for reliable personalization remains weak.** In particular, the nonlinear regressor lost on the cases where its personal adjustment had the opposite sign to the field's.

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m studies.field.challenge` from the project root. See [code](challenge.py), [results](challenge.json), [original proxy](README.md) and [checks](../../tests/test_field_challenge.py).

## Identical information for each method

Use 1,300 reference participants and 458 held-out participants from Twin-2K. A participant rated the risk and benefit of each object on seven-point scales at two times. In each fold, hide **all** answers about one object from fitting, including its reference mean. Each test person supplies only six earlier answers about the three remaining objects. Predict the missing object's later risk minus benefit, ranging from −6 through 6. Rotate through bicycles, alcoholic beverages, chemical plants and pesticides.

The main measure averages the sample variance of prediction errors across the four folds. This cancels the unknown object offset and measures differences between people. The raw MSE still includes the cost of guessing that offset. All point models use the average later contrast of the three training objects as their starting level, explicitly or via the pooled categorical prior. The reported 95% paired intervals resample the 458 people 3,000 times and preserve the dependence across folds. Positive gains mean lower loss. Intervals condition on the four fixed objects and the trained predictors. These exploratory comparisons reuse the same respondents as earlier studies, without multiplicity correction or a fresh confirmatory sample.

| Method | Individual MSE | Raw MSE | Gain over field, 95% interval |
|---|---:|---:|---:|
| Gaussian field | 5.037 | 14.024 | — |
| No personal adjustment | 4.945 | 14.013 | 0.092 [−0.020, 0.197] |
| Linear ridge on two ratings | 4.957 | 13.963 | 0.080 [0.044, 0.116] |
| RBF kernel on two ratings | 4.909 | 13.909 | 0.128 [0.065, 0.190] |
| RBF on contrast alone | 4.909 | 13.912 | 0.128 [0.072, 0.183] |
| Executable threshold rules | 4.937 | 13.973 | 0.100 [−0.011, 0.213] |
| Hierarchical categorical model | 4.970 | 14.129 | 0.067 [0.002, 0.132] |

The two-rating RBF improved by 0.048 [0.007, 0.088] over the original raw ridge. Its gain over no personal adjustment was only 0.036 [−0.044, 0.115]. No alternative establishes that the history reliably adds useful information across these objects.

| Object | No adjustment | Gaussian field | RBF | Rules | Classes |
|---|---:|---:|---:|---:|---:|
| Bicycles | 3.021 | 4.164 | 3.440 | 3.453 | 3.660 |
| Alcohol | 5.260 | 5.035 | 5.097 | 5.311 | 5.075 |
| Chemical plants | 6.075 | 5.832 | 5.874 | 5.820 | 5.906 |
| Pesticides | 5.426 | 5.117 | 5.225 | 5.163 | 5.240 |

The RBF's entire average advantage over the field comes from reducing the harm on bicycles. The field did better for each other object. In 264 of 1,832 person–object cases, the RBF and the field moved in opposite directions relative to the common baseline. Average squared errors on those cases after removing each model's full-fold average error were 4.744 for RBF and 4.674 for the field. The rules disagreed with the field on 576 cases and lost 5.508 to 5.199 there. These descriptive subsets use the sign of the predictions alone to select cases.

## What changed

* **RBF kernel ridge** uses the same two mean-centered rating channels as raw ridge, or their difference. Each of the three available objects becomes a training target in turn, with a two-object history. At inference the model uses all three available objects. The kernel length is one rating point and the penalty is 0.03 on average loss. Linear ridge scored 4.959 with that penalty and 4.957 with its original 0.05. An RBF is a smooth nonlinear predictor. The Gaussian shape of its similarity kernel does not require Gaussian response errors. This comparison tests the conditional mean, not the response distribution.
* **Rules** encode eight hypotheses as text paired with executable predicates in `RULES`. For example, “High risk triggers a warning unless benefit is also high” fires if any earlier risk is at least six while that object's benefit is below six. Another rule checks for both strong net harm and strong net benefit in the same history. Each predicate is centered on its training frequency for the available objects. A ridge fit with penalty 0.03 learns how much the indicators change the prediction. These are author-defined discontinuities with learned weights. The model does not infer an individual's inviolable constraints or parse people's explanations.
* **Hierarchical categorical model** gives each person a latent class. Conditional on class, the three objects each have their own joint 13 × 13 probability table over the two waves of contrast scores. Modeling both occasions jointly permits same-object consistency without attributing it to a shared trait. Fit four classes by EM with one seeded initialization and smooth each table toward that object's pooled table with 25 pseudo-observations. At test time marginalize over unseen late ratings to infer class weights from the three early scores. Average the class-conditional later distributions uniformly across training objects to forecast an unseen one, then average over the person's posterior classes. The class count, smoothing and optimizer are experimental choices. The classes need not correspond to psychological types.

## Distributional check

The normalized ranked probability score averages squared cumulative probability errors at the 12 thresholds. Smaller is better. For the field, mix Gaussian predictions over the three source intercepts, adding local and observation variance to posterior shared variance and discretizing at half-points. This is an extension for distributional scoring only. The original field's point predictions above are unchanged.

The Gaussian mixture scored **0.18720**, the pooled empirical distribution without personal information 0.18882, and the categorical model 0.19013. The field beat the categorical hierarchy by 0.00293 [0.00183, 0.00406]. A well-scoring distribution can benefit from smoothing even when its personal mean transfers poorly. The comparison changes several structural assumptions at once and does not isolate a causal effect of Gaussianity.

A risk rating records a belief about danger. It supplies no direct evidence that someone would reject an option at any price. The controlled intervention bank still needs real participants and repeated choices on both sides of proposed thresholds to test vetoes.
