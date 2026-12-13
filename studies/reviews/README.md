# Can a reviewer’s words predict their taste in other beer styles?

**The planned test failed.** For 342 held-out BeerAdvocate accounts, replacing their prose with other reviewers’ descriptions of the same beers at the same overall ratings hurt forecasts. Yet adding the authors’ own prose to an already strong numerical model reduced error by only 0.025%, with uncertainty spanning zero. A model trained on replacement prose also came close. The swap may disrupt how the model interprets the ratings. It offers insufficient evidence that collecting prose improves predictions.

## What was predicted

The [local plan](PLAN.md) fixed eligibility and the two required comparisons before scoring. We fit on 7,094 reviews by 313 accounts in 2010 and tested on 7,996 reviews of 2,805 beers in 2011. Each account contributed 16 past reviews and 6–32 later ratings on styles absent from those 16. Each target had at least ten earlier reviews from independent accounts. Forecasts assume we know which beers a person will review. The sample favors active reviewers and well-covered products.

For each target we subtract the independent mean rating. We then center these residuals and their forecasts separately within each person and average squared errors first within people, then across people. A constant tendency to rate high or low earns no credit. Positive gains below mean lower error with the full model.

| Model | Contrast MSE | Full model gain (paired 95% interval) |
|---|---:|---:|
| Independent consensus | 0.293110 | 0.001212 [−0.001276, 0.003595] |
| Numerical history | 0.291972 | 0.000074 [−0.001009, 0.001130] |
| Unordered words and ratings | 0.292361 | 0.000463 [−0.000172, 0.001128] |
| Matched prose at test only | 0.293093 | 0.001195 [0.000185, 0.002186] |
| Matched prose at fit and test | 0.292632 | 0.000734 [−0.000452, 0.001918] |
| Full | 0.291898 | — |

On 15,331 pairs with consensus within 0.1 points and unequal observed ratings, the full model predicted the higher rating 55.10% of the time versus 55.33% for numerical history. The difference was −0.23 percentage points [−1.50, 1.10]. Forecast ties earn half credit. Each of 337 qualifying people counts equally. [Aggregate metrics](metrics.json) use 10,000 paired whole-person bootstrap draws conditional on fitted weights, reference data, donors and product pool. Intervals are marginal.

## How the comparisons work

The numerical model transfers overall and aspect ratings via shared raters, latent factors, brewery and product descriptions from independent accounts. Unordered words add the reviewer’s vocabulary, including versions weighted by overall and taste deviations. The full model adds cues for excess or deficiency, evaluations and local context learned from independent ratings. Each channel transfers through product vocabulary and collaborative factors. All fitted models minimize equal-person centered loss with a ridge penalty of 0.05 on standardized coefficients. The penalty and pair threshold were implementation choices outside the plan.

The swap holds the person’s five scores fixed. Donors match item and overall rating exactly. Only 28.4% match all four aspects, with mean absolute mismatch 0.190 rating points per aspect. Residual aspect information, writing habits and account differences can affect this comparison. Separate account groups supply reference data, donors, calibration and test outcomes. All reference features and donors predate each January cutoff. Product style and brewery are constant within item in this archive. Historical timestamps cannot rule out later edits.

## Provenance and reproduction

The [Stanford SNAP BeerAdvocate page](https://snap.stanford.edu/data/web-BeerAdvocate.html) credits McAuley, Leskovec and Jurafsky (ICDM 2012) and McAuley and Leskovec (WWW 2013). It says the dataset is no longer available at BeerAdvocate’s request. We used a locally cached archive. No redistribution rights are assumed. This directory distributes code and aggregates only. Keep the source and all derived individual data private. Rebuild only if authorized to use a local copy.

From the repository root with its requirements installed, run the offline synthetic tests. For a full rebuild place the authorized archive at `studies/reviews/.cache/beeradvocate.txt.gz` in an otherwise empty cache. [The reader](data.py) verifies SHA-256 before indexing. Existing panels need only the evaluation command.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -p test_reviews.py
python -m studies.reviews.build
python -m studies.reviews.evaluate
```

Recorded environment used Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and scikit-learn 1.8.0.
