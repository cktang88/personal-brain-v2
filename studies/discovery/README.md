# Can unexplained answers teach the system a new semantic distinction?

**The mechanism can grow its vocabulary. It has yet to show reliable transfer of the additions.** On Twin the first added distinction improved prediction on development topics for two disjoint groups of people. Even after two further additions passed the same criterion, the resulting model did slightly worse on the final topics. On the Young People Survey one new dimension produced a small gain.

## What the learner does

1. Start with the [portable interview](../../brain/neural.py) chosen for development topics. Reserve the 16 interview ratings as inputs. Use only the other 52 Twin or 71 taste source items for discovery. Fit across 1,300 and 610 reference people respectively. Neither target responses nor inferences about particular people are supplied to the annotators.
2. For every source rating, predict the person's deviation from the item mean using all the other non-interview source ratings. Compute the exact leave-one-item-out residual under semantic ridge. With feature matrix F and centered ratings Y, set A = (FFᵀ + 2I)⁻¹. Residual column j is (YA)ⱼ / Aⱼⱼ. Missing source entries have zero centered values throughout.
3. Look for *coherent mistakes predictable from the separate interview*. For each of two disjoint halves of the reference population, form a matrix of residual-to-interview covariances C. Take the leading positive eigenvectors of the symmetrized cross-product C₁C₂ᵀ. This emphasizes item patterns that recur across people. No single person's surprising response suffices. The split is a stability heuristic, since both halves share centering, scaling and design.
4. The [proposal generator](../../brain/discovery.py) maps each of up to six such patterns back to text by regularized regression on centered, normalized MiniLM, Qwen3 and Qwen3 endorsement differences. The learned direction can distinguish statements assigned identical original feature vectors. It remains limited by its text encoder. For a second route, two fresh language-model agents each received **only** their survey's first six source patterns and source texts. Each wrote a rubric before viewing the remaining item texts, then scored them without labels. See the [Twin signals](twin_signals.csv), [rubric](twin_rubric.md) and [scores](twin_axes.csv) or [taste signals](taste_signals.csv), [rubric](taste_rubric.md) and [scores](taste_axes.csv). The written hypotheses are frozen. Generating another batch of written hypotheses requires a new annotator. Numerical projections are regenerated each round.
5. Append a single candidate, scaled to 0.15 or 0.40 times its unit-RMS score with outliers capped at three before scaling. Rank candidates on new questionnaire blocks using half the development people. Test the best candidate on another 50 people on Twin or 25 on taste. Both groups must improve in mean squared error. Stop after a failure or three accepted additions. Each round uses a different confirmation group but the same development items. The original interview configuration also used these development data. These checks are gates, not significance tests.
6. Freeze the basis and refit the identical portable linear estimator using fitting participants' other source and development responses. Score the previously held-out people and domains. No test ratings enter any fit. This is a cohort-level method. A new person updates numerical coefficients. They do not automatically create a new written concept with each answer.

## Results after sixteen answers

| Basis | Twin, 458 people | Young People Survey, 250 people |
|---|---:|---:|
| Fixed signed features | 1.23708 | 1.32237 |
| Fixed plus all Qwen3 features | 1.23727 | 1.32285 |
| Fixed plus all written axes | 1.24713 | 1.33931 |
| Growth from projected residuals alone | 1.23815 | 1.31783 |
| Growth with written candidates also eligible | 1.24115 | 1.31783 |
| Repeat selection with scrambled relationships | 1.23702 | 1.32337 |
| Scramble the accepted axes, same width | 1.23783 | 1.32275 |

The scrambled search permutes source patterns before text regression, or permutes the candidate rubric scores within the source and development sets. For rubric candidates the final test texts retain their assigned scores in that control. The matched-width control permutes all added columns together within each bank, including the test items. Both controls average errors over 32 seeds. They estimate the effect of extra capacity under specific disruptions, without ruling out every possible artifact.

Twin accepted a hypothesis about generating alternatives, then two projections of the residuals using Qwen3 endorsement differences. The reduction relative to the fixed basis was −0.00407 [−0.00831, 0.00002]. The taste search kept only a projection of the third pattern onto ordinary Qwen3 text and rejected the next proposal. Its reduction was 0.00454 [0.00002, 0.00900]. Neither the movie nor spending subdomain alone excluded zero. Intervals resample people and keep the small item banks fixed. These are exploratory comparisons on previously used panels with no multiplicity adjustment.

The failure is informative. New people in the same development topics can confirm a dimension that subsequently fails on another topic. An acceptance test with independent topic families, repeated judgments and enough families for domain-level uncertainty is needed. A good-sounding name does not identify a person's mental process.

## Reproduce

Run from the repository root. The first command regenerates the text and source-signal inputs. The second uses the archived annotations and [text embeddings](../encoders/README.md), and writes [scores](results.json) and two aggregate models. The stored models encode the study bank. Extending a text projection to arbitrary new sentences requires retaining its fitted Direction and the corresponding encoder. The [relationship interview](../reversals/README.md) offers an alternative for new questions.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m studies.discovery.inputs
python -m studies.discovery.run
python -m unittest tests.test_new -v
```
