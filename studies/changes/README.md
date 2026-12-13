# When will the same person choose differently?

**Three answers helped predict changes in lottery choices. The evidence for waiting decisions was weak.** Planning all three questions ahead offered no clear advantage over a well-chosen fixed set. In a follow-up, asking one related question at the new stake helped. Ordinary variance reduction outperformed the proposed method for distinguishing rules on lotteries.

## Why test changes?

A learner can predict a person's frequent answer and still miss what changes their mind. Here it predicts the signed difference between two choices by the same person at matched incentives. For lotteries we compare choosing the lottery under losses versus gains at 14 common offsets of the sure amount from expected value. For waiting we compare choosing the later payment when the alternative is immediate versus delayed at seven common positive premiums. The primary score is squared error on the difference, averaged first within person. A switch can reflect response noise or presentation order. These survey answers establish neither real transactions nor causal effects.

The [study plan](plan.md) uses [Toubia et al.'s Twin-2K-500](https://arxiv.org/abs/2505.17479) survey. Its [human responses and catalog](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500/tree/f883165a3026fde855dfd448e0cd16443ab257b6/question_catalog_and_human_response_csv) are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We reuse the main study's split of 1,300 reference, 300 development and 458 test participants. The learner fits on $6 and $8 choices, asks each test person three $8 questions per task and forecasts both $10 conditions. The $10 lottery spread widens, and the waiting interval doubles from one to two weeks. The investigators inspected some reference-group $10 summaries during feasibility checks. No $10 answer entered model fitting or selection in the main test.

## Two ways to generalize

[Empirical matching](../../brain/contrast.py) transfers reference participants' $6 differences. It favors people matching the three answers and shrinks estimates toward the population mean. Dynamic programming searches the three-question decision tree using leave-one-person-out error. The fixed comparator searches all 3,276 lottery triples or 364 waiting triples.

[Decision rules](programs.py) compute choices under changed consequences. [The learner](../../brain/rules.py) pools rules that agree on every historical answer, fits their prevalence with response noise and retains their range of predictions. For example, zero waiting cost and 2% weekly discounting both predict waiting on every historical row. They disagree on whether to take $9.75 in five weeks or $10 in seven weeks. The robust selector discounts questions whose value depends on choosing among such indistinguishable rules. These bounds depend on hand-specified rules. [Adaptive discrimination has precedents](../../research/related_methods.md). This experiment tests a specific proposal and establishes no priority claim.

## Results

Lower change error is better. [Full scores](economic.json) include individual-choice Brier scores, accuracy and paired differences.

| Three-question method | Lottery | Waiting |
|---|---:|---:|
| Population mean, zero questions | 0.3717 | 0.1857 |
| Random triples, 256 draws | 0.3090 | 0.1870 |
| Fixed triple | 0.2835 | 0.1884 |
| Ridge on fixed answers | 0.2830 | 0.1912 |
| Greedy | 0.2883 | 0.1865 |
| Lookahead for individual answers | 0.2794 | 0.1886 |
| Lookahead for changes | 0.2826 | 0.1854 |
| Rules without reference people | 0.3222 | 0.1821 |
| Rules, ordinary selection | 0.3168 | 0.1824 |
| Rules, robust selection | 0.3117 | 0.1819 |
| Empirical matching on robust questions | 0.2984 | 0.1822 |
| Blend on those same questions | 0.2984 | 0.1797 |

Change-focused lookahead reduced error versus pooled by 0.0891 [0.0676, 0.1124] for lotteries and 0.0003 [−0.0139, 0.0148] for waiting. Versus fixed, both intervals include zero. The blend calibrated on development participants' $6 answers assigned rules 0% weight for lotteries and 25.7% for waiting. Its waiting gain over matching on identical questions was 0.0025 [0.0010, 0.0040]. Intervals use 3,000 paired participant bootstrap draws on fixed grids without multiplicity correction.

## Does one question at the new stake help?

The [exploratory follow-up](challenge.json) reused the 300 development participants. After three shared $8 probes, each strategy asked another $8 question or a $10 question from an odd-indexed row. Only even-indexed $10 rows in both conditions were scored. This changed access to the target setting and the evaluation grid.

| Fourth question | Lottery | Waiting |
|---|---:|---:|
| Another $8 question | 0.3034 | 0.1518 |
| $10, separate historically indistinguishable rules | 0.2379 | 0.1372 |
| $10, ordinary variance reduction | 0.2278 | 0.1381 |
| $10, maximum answer uncertainty | 0.2370 | 0.1356 |

With equal access, rule discrimination raised lottery error by 0.0101 [0.0026, 0.0178] versus ordinary selection. Its waiting advantage was uncertain. This internal follow-up needs independent replication. See also the [negative moral transfer test](moral.md).

## Reproduce

Run from the repository root after installing the project requirements. First use fetches two checksum-verified files into `.data` or `BRAIN_CACHE`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m studies.changes.economy
python -m studies.changes.challenge
```
