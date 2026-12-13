# Do the words viewers use reveal what they will like?

**The planned test was null.** With twelve rated and tagged films per viewer, adding the viewer's own tags to a strong predictor reduced within-person error by 0.044%. A separate exploratory test found a small benefit from looking up other viewers with shared vocabulary. The way people paired those terms with their ratings did little to explain that benefit. Neither model reached the [plan's](plan.md) 5% threshold.

## Data and permitted use

The source is [GroupLens MovieLens 32M](https://grouplens.org/datasets/movielens/32m/), generated October 13, 2023, with 32,000,204 ratings and 2,000,072 tag applications from 200,948 people. These are logged human actions. A tag may be a description, a reminder or a personal judgment. No participant was asked to explain a decision. The archive is fetched from [GroupLens](https://files.grouplens.org/datasets/movielens/ml-32m.zip) with SHA-256 `e4a68655d7386b8f95f2f2424b2ff975dfdd15ffd59e0d864a14dca43e99d6ee`.

Read the [MovieLens license and documentation](https://files.grouplens.org/datasets/movielens/ml-32m-README.html) or `ml-32m/README.txt` in the archive. GroupLens permits research use subject to its terms. Acknowledge the dataset in resulting publications, imply no endorsement, and preserve the same conditions when redistributing the data or transformations. Commercial or revenue-bearing use requires prior permission from a GroupLens faculty member. The data carry no warranty. Keep the local cache private. It includes individual histories and free text. Only aggregate results accompany this code.

Please cite F. Maxwell Harper and Joseph A. Konstan (2015), [The MovieLens Datasets, History and Context](https://doi.org/10.1145/2827872), ACM Transactions on Interactive Intelligent Systems 5(4), article 19.

## Reproduction

Run from the repository root with Python 3.11 or later. The reported run used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and scikit-learn 1.8.0.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install -r requirements.txt
python -m unittest discover -s studies/tags -t .
python -m studies.tags.experiment
python -m studies.tags.retrieval
```

Tests use synthetic fixtures and run offline, including under root-level `python -m unittest discover`. The two experiments share an ignored `studies/tags/.cache/`. The first run downloads about 239 MB and needs several GB of RAM. Start with an empty cache to regenerate the rating matrix, reference factors and participant split. The scripts write [results.json](results.json) and [retrieval.json](retrieval.json). Fixed seeds govern randomized SVD, development folds and the paired bootstrap. Small numerical variations across libraries are possible.

## What the forecast could see

* Before January 2015 UTC, 8,263 films qualified with at least 100 ratings each. We used 18,835,485 ratings to estimate regularized item quality and an 80-dimensional collaborative representation. The community descriptions contain 317,540 distinct viewer, film and normalized tag triples with 23,483 terms. Genres and release years come from the 2023 metadata snapshot. Historical revisions of those fields are unavailable.
* First recorded activity in either log assigns a person to a cohort. Development entrants from 2015–2017 contributed 8,492 outcomes from 297 people, all before 2018. Test entrants from 2018 onward contributed 13,022 outcomes from 446 different people. No test participant contributes to historical features or model fitting.
* Each person's first twelve catalogue films with both a rating and tag form the history. Order by the later of the rating and first tag timestamps, then by film ID. Reveal only tags available at that pair's completion. Evaluate on the next 12–32 catalogue ratings strictly more than 24 hours after pair twelve. Exclude any film the viewer had already tagged by pair twelve. The release has one rating per viewer and film in this cohort. Unrecorded viewing and changes to earlier ratings remain possible.
* Three and six observations use prefixes and the same later targets. Selection requires completing the full history and returning to rate more films. These results apply to this selected group and the films they chose to rate. They cannot establish effects on what someone watches, or on people who never tag films.

## Planned comparison

The baseline uses the same films, scores, community descriptions, genres, years and collaborative similarities. It combines kernel predictions with ridge regression, tuning regularization in four folds of whole development viewers. The unsigned model adds personal mentions and groups films with common tags. The signed model also weights those relationships by the viewer's rating deviations. Exact terms, character fragments, collaborative centroids and co-tagged examples allow different kinds of transfer.

The main loss averages sample variances of rating errors across viewers, giving every viewer equal weight. This is half the mean squared error of all within-viewer rating differences. Positive gain means lower loss. Intervals are percentile limits from 3,000 paired resamples of test people with fitted models held fixed. The JSON gain arrays give the estimate, lower bound and upper bound. Secondary comparisons have no multiplicity adjustment.

| History | People | Baseline loss | Signed loss | Gain and 95% interval |
|---|---:|---:|---:|---:|
| 3 | 446 | 0.678672 | 0.678064 | 0.000608 [−0.001251, 0.002464] |
| 6 | 446 | 0.668119 | 0.667875 | 0.000244 [−0.002437, 0.003093] |
| 12 | 446 | 0.662536 | 0.662243 | 0.000292 [−0.002709, 0.003626] |
| 12, exact term overlap | 426 | 0.640455 | 0.641297 | −0.000842 [−0.006085, 0.004555] |
| 12, at least one new genre | 424 | 0.702005 | 0.700533 | 0.001472 [−0.003929, 0.006926] |

Slices require two eligible outcomes per viewer. The combined overlap and genre slice requires both conditions on the film. It does not establish that a specific term crossed genres. At twelve observations, raw MSE went from 0.93893 to 0.93740. Pairwise accuracy went from 63.44% to 63.28%, excluding true ties and giving predicted ties half credit. Accuracy on pairs the population ranked backwards went from 26.93% to 26.82%.

The unsigned model scored 0.662658 and cyclically rotating the tag sets scored 0.663455. Neither comparison resolved an advantage for the original pairing. Substituting another viewer's full tag-derived feature block raised loss to 0.670353. Such a substitution changes the films behind the features and can introduce inconsistent evidence. After the initial run we replaced a test-to-test match that could draw later profiles with the nearest development profile, allowing reuse. Matching uses only rating mean and spread, mean historical film quality and log vocabulary size. All other results reproduced unchanged.

## Exploratory historical neighbors

A word may identify a community of viewers even if it has little direct value as a property of the next film. After inspecting the planned results, we indexed 5,488 pre-2015 taggers. For each future film, we pooled historical rating deviations from item quality and shrunk viewer bias. Similarity first used shared tagged films, then shared vocabulary. Each index supplies weighted residuals and overlap mass. A signed version also uses the alignment of rating deviations on the shared dimensions. We refit the development ridge for each feature set and reused the twelve-film test cohort.

| Predictor | Loss |
|---|---:|
| Original baseline | 0.662536 |
| Add neighbors by tagged films | 0.658679 |
| Also match vocabulary without rating direction | 0.656910 |
| Also use rating direction for vocabulary | 0.656904 |
| Rotate tag sets before computing vocabulary weights | 0.656352 |

Adding vocabulary to film neighbors yielded 0.001775 [0.000336, 0.003237] gain. Pairwise accuracy rose from 63.71% to 63.86%, a 0.15 percentage point gain [−0.05, 0.34]. Signed vocabulary improved loss by only 0.000006 [−0.000442, 0.000484] over unsigned vocabulary and failed to beat rotation. The total 0.85% relative reduction includes matching on films alone. Shared language may capture viewing habits or tagging conventions. Evidence for a transferable personal criterion remains weak. These intervals describe reuse of the same panel after the initial analysis. Independent replication would be needed to confirm the retrieval finding.
