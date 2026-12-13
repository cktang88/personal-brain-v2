# Does usefulness change the cost of complexity?

**A falsifiable interpretation of the uploaded research report.** The best idea in the report is to measure whether a specific change matters to the same person across very different contexts. The step from this idea to a neural representation remains open. A high score on familiar questionnaire items cannot settle it.

## A more discriminating experiment

Consider someone who welcomes a more reliable system even if it is more complex. They may simply weight reliability more heavily. To test whether *the added part doing useful work* matters independently, rate five versions of the same design. The [function bank](function.csv) supplies two instances each for software, writing, buildings and scientific models.

| Version | Extra part | Outcome | Source of outcome |
|---|---|---|---|
| A | absent | ordinary | existing mechanism |
| B | absent | improved | existing mechanism |
| C | present | ordinary | existing mechanism |
| D | present | improved | existing mechanism |
| E | present | improved | added part |

For each person estimate the cost of an extra part C−A, the value of improved performance B−A, the interaction (D−B)−(C−A), and the change E−D when the added part is responsible for the improvement. A purely additive judgment rule predicts zero for the last two. The last contrast holds stated performance and component count fixed. It could still reflect perceived plausibility, distrust of the premise or an inference about maintenance. Ask independent human reviewers to identify intended and unintended changes before fielding. Rotate wording and counterbalance presentation order. Repeating variants can cue the intended hypothesis.

There is a second [bank of paired edits](stimuli.md) about preselection, showing uncertainty and ornament. Its four contexts share presentation conventions. A study should also vary the medium and language before interpreting transfer as broad. **Both banks are original experimental materials. No human ratings of them have been collected.**

## Run the local pilot

After installing the root dependencies, run from the checkout. Record one person at a time. The pilot requests consent and uses a random code. The first command administers one sitting. Resume for the second with the printed code.

```sh
python -m studies.field.collect --bank function
python -m studies.field.collect --bank function --resume SESSION_CODE
python -m studies.field.score --bank function --responses studies/field/.responses
```

Substitute `stimuli` for the paired-edit study. Records stay on disk in an ignored folder as unencrypted JSON with user-only file permissions. Protect the directory and keep codes private. Deleting a record removes it from subsequent runs. The local prompt is for pilot use. Research recruitment, publication and pooling need explicit participant consent for those uses. No responses are sent anywhere. The software minimum of four completed records permits a train/test split and has no statistical meaning. Freeze the cohort, split and endpoints before evaluation.

For the function bank each person rates 20 versions in each of two sittings. In each fold, the personal model receives **15** first-sitting ratings from three domains. It predicts changes among the five second-sitting versions in a fourth domain. The participant has rated a different example of that domain, which the predictor cannot see. The paired bank uses 18 source ratings and six target versions. Both sittings use different base cases, so repetition measures transfer across exemplars. An additional exact repeat after a delay would be required for test–retest reliability. The script omits free-text rationales to keep a clean rating baseline.

## What is estimated

[Field](../../brain/field.py) learns three covariance matrices from the training participants. Cross-domain, cross-exemplar products of item-centered changes estimate shared variation. Same-domain, different-exemplar products also contain context-specific variation. The remaining variance is treated as noise. Project each component to the positive semidefinite cone. For a new person, condition a Gaussian model on their observed changes. The result is a mean and uncertainty for the shared deviations, plus residual uncertainty for a new context. `Field.export` returns a JSON-compatible portable state. `next_probe` ranks candidate measurements by expected reduction in uncertainty about the shared effects. The fixed bank experiment uses all available probes to control exposure. The Gaussian planner's uncertainty depends on which questions were asked, and the posterior mean also depends on their answers.

This is an intentionally restrictive model. It assumes comparable scales, additive context deviations and exchangeable settings. A few settings cannot identify arbitrary transfer between domains. The edit axes are proposed by the experimenter. The learned covariance can support a combination of them or shrink one toward zero. It does not discover arbitrary semantic axes.

[Scoring](score.py) excludes the target domain from **everyone's** fitting data. The main loss is the across-person variance of signed prediction errors. It equals half the average squared error on differences between people, canceling any unknown target-wide offset. Raw MSE is reported separately with the average of the training-domain means as the intercept. Person bootstrap intervals condition on the exact domains and training cohort. The same-object earlier rating is a privileged comparison. For the new banks this would be the other example in the held domain, not an exact repeat.

## Evidence available now

`python -m studies.field.score` runs a narrower diagnostic using [Twin-2K](../frontier/README.md) on 1,300 reference people and 458 test people. It uses risk minus benefit for bicycles, alcoholic beverages, chemical plants and pesticides. Train with three objects, reveal six earlier ratings per test person, predict the fourth object's later contrast, and rotate. Both scales run 1–7. This changes the **question** about an object. It is not a controlled edit of that object. Participants and outcomes overlap prior studies. Results are exploratory.

| Predictor | Individual contrast MSE |
|---|---:|
| No personal effect | 4.945 |
| Predict raw ratings with ridge, then subtract | 4.957 |
| Ridge using differences alone | 4.959 |
| Shared field | 5.037 |
| Unshrunk average of earlier deviations | 5.798 |
| Same object's earlier difference, privileged | 3.934 |

[Full results](proxy.json). The field lost to raw ratings by 0.080 MSE (paired 95% interval 0.044–0.116). Transfer helped for chemical plants and pesticides and hurt for bicycles. A single reusable sensitivity is a poor assumption here. The stronger controlled-intervention hypothesis remains untested.

## What would change the conclusion

A finite difference is a measurement, not a derivative with respect to an identified direction in cognition. Learning from the same paired ratings does not create extra label information. With a common feature matrix and equal regularization, ridge on differences of outputs equals the difference of ridge outputs exactly. The scorer checks that identity. Changing inputs, their regularization or the experiment itself can matter.

A decisive study should randomize the **data collection** (independent ratings vs matched edits) and cross it with **how the learner uses the data** (point vs contrast loss), holding total human time and labels fixed. Include model families able to represent interactions. Test on genuinely new domains and independent wording. Measure repeatability of the change itself. The report's proposed ratio to repeat agreement can blow up near zero and can exceed one. Report absolute paired gains and uncertainty before any ratio. Twenty-five experiments may require far more than 25 judgments. The proposed comparison with 10,000 casual observations is a conjecture.

## A pilot that starts with the person's own distinction

Run `python -m studies.field.construct` to try the [triad protocol](construct.py) locally. It draws the source domain at random and shows B, D and E with matched stated outcomes. Identify a difference in your own words, choose which side you prefer and give a condition under which the preference could change. The program freezes a prediction from the grouping and preferred side before collecting ratings. It compares that prediction against the first domain's rating pattern, a preference for fewer parts and indifference. Testing uses the second exemplar of each of three other domains, with order randomized. Errors on signed orders cost 0 for agreement, 1 for a tie on only one side and 2 for reversal.

The first implementation transfers a split among corresponding experimental versions. The prose and exception are private prompts for the person. The learner does not interpret them, infer a causal principle or know if the same grouping is meaningful in another domain. Priming, version matching and timing can affect the result. No answers are retained. No human evidence for this new pilot is claimed. See the [psychometric audit](../../research/psychometrics.md) for the repertory-grid rationale.
