# Can a few examples reveal how one person applies a new distinction?

**One person's ratings carried information across two familiar groups of objects.** Starting with the wording of a freshly elicited distinction, its position in an interview and two ratings that identify the preferred pole, four more ratings reduced root mean square error (RMSE) by 4.1% and 5.3% in opposite directions. Against an ordinary joint regression with the same information, the advantage shrank to 0.7% and 1.0%. When the target group had never been rated in training, a simple change in overall level and scale explained the improvement.

These are exploratory results on one person after **five complete earlier interviews**. They say little about learning a new person's judgment from six answers.

## Reproduce

Use the root Python dependencies. The first command downloads ten checksum-pinned XLSX files from Zenodo into `~/.cache/personal-brain/15588170` or a directory specified with `--cache`. Later runs reuse the files. No API key or spreadsheet library is needed. Only aggregate metrics are stored in [results.json](results.json).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m studies.grids.experiment --output studies/grids/results.json
python -m unittest studies.grids.test_grids
```

[Mark Heckmann (2025), German Parties and Politicians – A Longitudinal Repertory Grid Dataset (2011–2012)](https://doi.org/10.5281/zenodo.15588170) is published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [loader](source.py) verifies [SHA-256 hashes](hashes.json), reads the complete worksheet despite its incorrect dimension metadata and checks identical column order. The analysis centers and reverses some scales, partitions the data, fits models and reports aggregate errors. The public record describes no separate consent terms. The benchmark makes no inference about the respondent's identity, affiliation or actual voting decisions.

## Task and information budget

The same person completed ten German-language interviews from May 2011 to February 2012. Each used the same 24 elements and eliciting pairs. The participant supplied ten bipolar distinctions per interview and rated the 24 elements on each 0–10 scale, yielding 2,400 complete measurements. Two elements describe a hypothetical party the respondent would vote for and one they would not. These anchors identify the preferred pole without interpreting the words. They are opposite endpoints in 91 of 100 rows and never tie.

Freeze the first five interviews for training (50 rows, 1,200 ratings). Forecast 50 later rows from September 2011 through February 2012 without updating from any later target. Each row is its own prediction problem. The model receives the new German pole descriptions, row position, two anchor ratings and *k* other ratings from a single source group. Count these inputs afresh for every row. Historical profiles use all 50 earlier rows. In the ordinary tasks, all elements have earlier ratings. The participant had seen the full set during elicitation, even where the model has no answers.

- **Organizations → people** asks for *k* of 13 organization ratings (five parties at two times plus three coalitions) to predict nine ratings of public figures, or 450 held-out cells.
- **People → organizations** reverses the groups for 650 held-out cells.
- **People → unseen coalitions** excludes all historical coalition ratings, including from tuning and question selection. Build three training targets by averaging the two current constituent parties for each known coalition. Score against 150 actual later coalition ratings. This tests a supplied compositional rule. The three coalitions also appear in the reverse task so these results are dependent.

No exact, order-independent pair of pole strings recurs across the split. The median cosine to the closest earlier wording is 0.505 using character TF–IDF. The eliciting pairs repeat and their assignments are unavailable. A later phrase can still express an old idea. This study measures how new **elicitations** transfer within one topic. The release contains no other domain.

## What the learner estimates

First fit kernel ridge regression from the two pole descriptions (sorted, character 3–5 gram TF–IDF) and row position to all earlier ratings. Add a unit kernel for matching row positions to the cosine kernel and use unit ridge. This baseline can exploit repeated prompts and familiar wording.

Next predict every historical interview while excluding that interview's ratings. Collect errors for each source and target on the same row. The key question is whether a surprise about one object forecasts *which other objects* will depart from the wording-based forecast. Form the covariance *C* of these errors. Rank source questions greedily by the estimated decrease in total squared target error,

$$
\frac{\sum_{t \in T} C_{jt}^2}{C_{jj}+4}.
$$

After each selection, subtract the corresponding rank-one conditional covariance update. The order depends on history and the target group. It is fixed before the new answers arrive. Use ridge regression with the same variance of 4 to map the selected source errors into a correction to the target forecast. The procedure uses standard conditional covariance and regression operations. The [implementation](experiment.py) also evaluates a single kernel regression combining wording, position and selected ratings, plus a nonlinear distance-weighted mixture of earlier examples.

## Results

RMSE in points on the 0–10 scale, lower is better. The table uses four source ratings plus two anchors where needed. The first three baselines need only the anchors. The control that changes level and scale projects the proposed correction onto a constant and the historical target mean profile, preserving the same source information.

| Model | Organizations → people | People → organizations | People → unseen coalitions |
|---|---:|---:|---:|
| Mean profile by element | 1.995 | 2.369 | 1.893 |
| Mean by row position | 1.884 | 2.158 | 1.811 |
| Wording and position | 1.771 | 2.040 | 1.768 |
| Ridge on four ratings alone after orientation | 1.840 | 1.973 | 1.768 |
| Distance-weighted analogs on the same four | 1.839 | 1.982 | 1.793 |
| Wording and position plus level and scale correction | 1.745 | 2.025 | 1.739 |
| Joint regression on wording, position and ratings | 1.710 | 1.952 | 1.746 |
| Forecasting the errors of the wording and position model | **1.698** | **1.933** | 1.740 |

The last model lowered RMSE relative to wording and position in all five later interviews for each familiar target group. The absolute gains over joint regression were 0.012 and 0.020 points. Pairwise ordering accuracy on unequal targets increased from 87.7% to 89.1% and from 84.9% to 85.8% compared with wording and position. It stayed at 93.4% for unseen coalitions. The simpler constituent mean profile already scored 94.5% there. Prediction ties earn half credit. In the JSON, `shape_rmse` removes the constant and historical mean profile from the **scoring error** after clipping predictions. It fell from 1.413 to 1.354 and 1.696 to 1.585, and rose from 0.624 to 0.627 on the coalitions.

| Source ratings added per distinction, plus two anchors | 0 | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Organizations → people | 1.771 | 1.733 | 1.727 | 1.698 | 1.669 |
| People → organizations | 2.040 | 1.979 | 1.949 | 1.933 | 1.906 |
| People → unseen coalitions | 1.768 | 1.767 | 1.785 | 1.740 | 1.722 |

## Falsification checks

- **Question choice.** With four uniformly random landmarks, the median over 128 schedules was 1.723, 1.973 and 1.750. Shuffling target errors within each training interview while preserving the selected questions gave 1.762, 2.045 and 1.779. These are algorithm controls. They supply no sampling uncertainty about other people.
- **Recurrent prompts.** For every test row remove the corresponding position and two most similar other wordings in *each* prior interview. Retrain direct ridge with fixed variance 4 on the remaining 35 rows, choosing four landmarks again. It scored 2.015 versus 2.068 for level and scale alone, 2.242 versus 2.444 in reverse, and 1.889 versus 1.889 on unseen coalitions. This removes obvious cues while allowing conceptual repetition.
- **Unknown polarity.** Mirror all earlier rating vectors with both signs and fit direct ridge. This map reverses its predictions exactly when all new inputs reverse, so centering and aligning the evaluation rows for scoring cannot supply the new preference sign. Four source ratings alone gave 1.967 and 2.005 versus 2.154 and 2.431 for orienting a fixed profile from those same answers. Historical anchors still inform the schedule.
- **Model selection.** Direct ridge, its level and scale control, and the mixture use leave-one-interview-out tuning on the first five interviews across four nonzero budgets and five variance settings. The correction model, stronger joint baseline and purged test were developed after inspecting the direct results. The late waves are an exploratory backtest. The 50 rows and hundreds of cells are nested in one person and repeated prompts. Replication requires new participants and genuinely new situations with a frozen protocol.
