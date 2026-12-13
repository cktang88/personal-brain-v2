# How much individual judgment repeats?

**The largest repeatable component was a person's distinctive response to a particular policy.** Its estimated variance was 0.875 squared rating points, about three times the 0.293 for a person's general level of support. This distinction changes how to evaluate Personal Brain. A conventional scale that measures average endorsement across policies treats idiosyncratic responses to each policy as sampling error. A model predicting which policies someone will endorse should try to explain precisely those responses.

This is a measurement audit of the [Twin-2K-500 data](../../research/methods.md) used for [the repeated preference test](../reversals/README.md). It fits no predictor and supplies no target answers or model parameters to any learner. The 458 held-out people rated the same ten US policy proposals twice on a 1–5 scale. The scripts align the later survey by respondent and verify all 20,610 pair classifications against the earlier experiment.

## What repeats depends on the question

| Quantity | Estimate | 95% interval over people |
|---|---:|---:|
| Correlation between each person's mean support for the same ten policies at the two occasions | .841 | .791–.882 |
| Correlation between personal policy profiles, removing person and policy levels | .696 | .670–.721 |
| Same profile correlation using within-person ranks with midranks for ties | .604 | .576–.632 |
| Exact same response to the same policy | 61.1% | 59.2–62.9% |

For each wave separately, subtract the person's mean and the policy's mean and add back the grand mean. This removes additive shifts due to someone generally answering high and a policy being popular. Correlate the resulting 4,580 values between occasions. This pooled correlation gives more weight to people with more dispersed ratings. Converting responses to ranks before centering reduces sensitivity to scale spacing. Differential use of ties, group membership and stable interpretations of repeated wording can still contribute.

Of 20,610 possible person-by-policy-pair comparisons, **8,860 (43.0%)** retained the same strict ordering and **1,086 (5.3%)** strictly reversed. There was a tie once in 6,181 (30.0%) and twice in 4,483 (21.8%). Rounding accounts for the percentages summing to slightly over 100%. Conditional on a strict order at both times, 89.1% [87.7%, 90.4%] agreed. A tie on a five-point scale could mean indifference or a distinction too small to observe. The earlier assignment AUC of 65.7% uses only the repeated strict subset, and it compares different people with opposite orders. None of these retest statistics is an AUC ceiling.

## A generalizability study

Following [Cronbach, Rajaratnam & Gleser](https://doi.org/10.1111/j.2044-8317.1963.tb00206.x) and [Brennan](https://doi.org/10.1007/978-1-4757-3456-0), decompose crossed ratings by person (p), item (i), occasion (o), all two-way interactions and a residual. The balanced ANOVA uses the 9,160 observed ratings. Values are in squared rating points.

| Effect | df | Mean square | Estimated variance |
|---|---:|---:|---:|
| p | 457 | 8.324 | .29275 |
| i | 9 | 96.277 | .10266 |
| o | 1 | .003 | −.00018 |
| p × i | 4,113 | 2.133 | .87507 |
| p × o | 457 | .718 | .03361 |
| i × o | 9 | .490 | .00024 |
| p × i × o plus residual | 4,113 | .382 | .38238 |

For example, the p × i estimate equals the difference between its mean square and the residual mean square, divided by two occasions. The small negative occasion estimate is a sampling artifact of moment estimation. The table preserves it. The projections below set it to zero. With one observation per cell, actual changes of mind, transient context and random response variation are inseparable. A stable p × i effect can reflect repeated wording, memory, shared group differences or an enduring preference. Estimating its variance does not show that another topic can predict it.

### Decision study for overall support

Suppose a score averages **a** new comparable policies on **b** comparable occasions. Write V for the estimated component variances, with subscripts denoting effects. For relative comparisons of people, error variance is D = Vpi/a + Vpo/b + Vpio/(ab). The generalizability coefficient G equals Vp/(Vp+D). For an absolute score add Vi/a + Vo/b + Vio/(ab) to D to obtain the denominator for Φ.

| Policies | Occasions | Relative G | Absolute Φ |
|---:|---:|---:|---:|
| 1 | 1 | .185 | .174 |
| 5 | 1 | .507 | .489 |
| 10 | 1 | .648 | .633 |
| 10 | 2 | .703 | .686 |
| 20 | 1 | .752 | .742 |

For ten policies at one occasion the respective conditional intervals are .583–.702 and .567–.688. The .841 correlation for the *same* item set includes each person's enduring reactions to those policies. The .648 projection concerns a mean over newly sampled policies. For a different objective, recovering the interaction profile itself at a single occasion, the ratio Vpi/(Vpi+Vpio) is .696. In this balanced two-wave design that ratio equals twice the cross-product of centered profiles divided by their combined sum of squares.

**Limits on the projections.** These are illustrative calculations under an exchangeable random-facet model and an equal-interval approximation to ordinal ratings. These ten policies were chosen by survey designers and include related themes. Two occasions provide just one degree of freedom for their main effect. We have little basis for assuming that new items or occasions are exchangeable with these. The projections do not estimate transfer to unrelated domains. Intervals are percentiles from 3,000 whole-person bootstrap samples, recomputing all means and variances, holding policies and occasions fixed. They omit uncertainty about sampling another item bank and time interval.

A stronger prospective test would vary the wording independently of the underlying policy, include similar decisions on different occasions and separate exact repeats from new examples. This would help distinguish repeatable reactions to a principle from repeatable reactions to particular wording.

## Reproduction

Run from the repository root. [Code](generalizability.py), [complete results](reliability.json) and [checks](test_reliability.py).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m studies.psychometrics.generalizability
python -m unittest studies.psychometrics.test_reliability -v
```
