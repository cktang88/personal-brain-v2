# Personal Brain

How much can sixteen answers tell us about how one person will judge something unfamiliar? This local research prototype learns from other people's answers, starts each new person with an empty history and predicts their ratings on other topics. **Personalization improved forecasts on two surveys. A general model of individual judgment remains unproven.** Direct language-model prediction had lower average rating error in the three original head-to-head comparisons.

## Run a local interview or replay

Use Python 3.11+ from the repository root. The experiments ran on CPU with Python 3.12. The first run for each panel downloads public survey files and [checks their hashes](brain/data.py). The default cache is `.data/`. No API key is needed.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m brain.relations --interview
python -m brain
python -m brain --panel taste --interview
```

**The first command after setup runs offline.** It uses the [relationship model](brain/relations.py) to update a numerical profile from up to sixteen answers and predict ten work-related self-ratings. Interview answers stay in memory. The two original panel commands below it use a separate signed-feature model. They replay a fixed interview on 458 people from Twin-2K-500 and run a live taste interview respectively. Either panel also accepts `--neural` to try a small tanh network.

## What to measure, and when to stop asking

A [psychometric audit](research/psychometrics.md) exposed a distinction between a reliable rating of someone and a reliable prediction of their **exceptions**. On a two-wave test of ten policies, the repeatable variation specific to a particular person and policy was roughly three times the variation in a person's general support level. [See the variance decomposition](studies/psychometrics/reliability.md). This interaction can include wording effects, prior knowledge and group cues.

| New experiment | What survived |
|---|---|
| [Graded response theory and adaptive testing](studies/psychometrics/measurement.md) | At sixteen prompts 418 different interview paths did about as well on policy matching as reusing a sequence chosen for another participant. |
| [Learning from personal writing](studies/voices/README.md) | A frontier model extracted information about relative values from three descriptions of the self. A local model that separated aspiration, duty and actuality failed the two-topic test. |
| [Testing the interpretation with real answers](studies/voices/correction_plan.md) | Four extra ratings reduced error in the estimated value profile by 1.93%. A fixed schedule was competitive. Giving the same answers to a fresh language model improved on the local update. [Random selection](studies/voices/randomized.json) was competitive. |
| [Creative judgment on new ideas](studies/ideas/README.md) | 245 people rated 128 held-out ideas. Four observations helped estimate how generously people scored ideas. Learning their individual creative criteria offered little more. |
| [Personal distinctions](studies/field/README.md) | Run `python -m studies.field.construct` to elicit a grouping and preferred side from three designs, then test it in three other domains. This prospective pilot has no human evidence yet. |

The writing and creativity experiments use real human outcomes. The added studies use overlapping people and do not constitute independent replications. See [reproduction instructions](studies/voices/README.md) for the optional text encoder and data. No personal prose is included in the distribution.

## Matching opposite preferences

[Who will consistently disagree?](studies/reversals/README.md) Two people ranked two policies in opposite orders on two occasions. With only their 16 answers on other topics, can the model assign the two orders to the right people? A forecast based entirely on the popularity of each policy scores 50%. Across 45 policy pairs, fixed signed features achieved **60.4%**, a language model's estimates of how answers relate achieved **64.7%**, and adjusting those relationships for overlapping evidence learned from 1,300 other people's interviews achieved **65.7%**. One environmental question accounted for much of this result. Actual order accuracy on persistent departures from the reference mean was only **32.7%**.

The local estimator uses a portable 16-coordinate state. Every target requires an estimated mean and associations with the interview items, which the research prototype obtains from frozen language-model annotations. No labeled examples of the target are required. On a direct comparison with the same 170 people and twenty targets, the language model had lower absolute-rating MSE, 1.199 vs 1.251. The local model's modest assignment advantages were inconclusive. The study is exploratory and reuses public panels.

## Original portable model

The [portable model](brain/neural.py) plans its interview **before it knows the target topic**. It maps your responses to 24 coefficients on Twin or 26 on the Young People Survey. Each forecast adds a personal adjustment to a question's baseline. [Replay results](results/neural.json) show mean squared errors of 1.2371 and 1.3224 for the default linear map, compared with 1.2439 and 1.3352 for the network. A coefficient is useful to the extent it predicts unseen answers. Its value alone cannot establish why a person chose something.

For shorter or longer histories, [`Brain`](brain/session.py) exposes `next_question()`, `observe(key, score)` and `predict()`. A new target supplied to `predict` needs a wording prior and signed attributes. The [Twin](research/semantic_features.md) and [taste](research/taste_features.md) codebooks describe these inputs.

## What changed when the interview could use the target wording?

In the [primary experiment](research/protocol.md), the planner could read the future questions. **All responses to the target topics were withheld from fitting and selection.** Language-model agents annotated question wording without seeing responses. The learner uses those annotations to estimate how answers might covary across topics, picks questions expected to reduce forecast error and updates predictions from each person's responses. The planned order is fixed for each target set.

Mean squared error on a 1–5 scale, averaged within each person first. Lower is better. Every interview column uses 16 offered prompts.

| Held-out panel | People × targets | Wording only | Random interview | Planned, ridge | Planned, selected model | Reduction vs wording, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| [Twin-2K-500](results/twin_new.json) | 458 × 62 | 1.3021 | 1.2406 | 1.2157 | 1.2139 | 0.0882 [0.0685, 0.1080] |
| [Young People Survey](results/taste_new.json) | 250 × 19 | 1.3920 | 1.3177 | 1.2723 | 1.2723 | 0.1198 [0.0896, 0.1505] |

- **What transferred?** Twin predicts values, minimalism, individualism and policy from other questionnaire blocks. The Young People Survey predicts movie and spending preferences from interests and outlook. Topic boundaries allow some semantic overlap.
- **How personal was the signal?** Exact ratings rose from 23.6% to 26.1% and from 27.2% to 31.8%. In a separate test, the learner matched two forecasts to the right people 72.5% and 73.6% of the time, against 50% chance. Pairs had similar average ratings and spread. Scoring removed shifts shared by a whole topic.
- **What earned its complexity?** Ridge nearly tied the selected model on Twin and was selected on taste. The [2–64 question curves](results/curves.csv) show diminishing returns. On Twin, 32 questions gave lower error than 64. The budget excludes learning from the 1,300 and 610 reference people respectively.
- **How certain is this?** Each bootstrap draw resamples participants, keeping both methods’ forecasts for each person together. Training data and target questions stay fixed. The [methods and provenance](research/methods.md) describe development splits, missing answers, scoring and survey licenses. Experiments that reuse these people are exploratory.

## Tests of the stronger claim

| Test | Finding |
|---|---|
| [Direct prediction](studies/blind/README.md) and [later self-reports](studies/future/README.md) | With the same 16 answers per comparison, GPT-6-family agents scored 1.1904 vs 1.2415 local on 96 people and 0.8927 vs 0.9573 on 192 others. Each comparison used one archived run and 12 targets. Exact model snapshots and pretraining exposure are unknown. |
| [New moral dilemmas](studies/trolley/README.md) and [three-question planning](studies/changes/moral.md) | Some personal differences transferred. At eight adaptive questions the model recovered only 14.7% of strict rankings where the population forecast failed. Looking three questions ahead lost to greedy selection on 11 of 12 stories. |
| [Exploration games](studies/horizon/README.md) and [delayed retests](studies/retest/README.md) | Personal history lost to a pooled model across game horizons. Some choices were predictable months later with a simple count of earlier choices. |
| [Previously answered targets](studies/frontier/README.md) | With 243 profile inputs and reference answers to the targets, a learned model improved ranked probability score over pooled ridge by 0.00133. Comparisons with newer model archives were inconclusive. |
| [Language encoders](studies/encoders/README.md) and [dynamic feature discovery](studies/discovery/README.md) | Qwen3-Embedding-0.6B improved on MiniLM on Twin. Signed annotations beat both encoders. New dimensions learned from unexplained answer patterns helped slightly on taste and hurt slightly on Twin. |
| [Nonlinear and hierarchical alternatives](studies/field/challenge.md) and [executable hypotheses](studies/veto/README.md) | A nonlinear kernel beat the Gaussian field on average, driven by one object. The moral rules model ordered more pairs correctly than a Gaussian mixture, but its own zero-answer prior did even better. |
| [Controlled changes](studies/field/README.md) | The proposed experiment separates the benefit of an improvement from whether an added component caused it. The new scenarios have no human ratings yet. A narrower test using existing human answers favored ordinary regression over a model of shared sensitivities. |

The [literature review](research/prior_work.md) and [related methods](research/related_methods.md) explain the baselines. All reported predictive scores use human outcomes. Model-generated forecasts and annotations are inputs to comparisons. Replay cannot measure how a different question order would change a participant's answer.

## Reproduce the main results

These commands rewrite the corresponding result files. Frozen item vectors and portable weights are included. Direct comparisons score archived forecasts locally.

```sh
python -m unittest discover -v
python -m brain.pilot
python -m brain.select
python -m brain.evaluate
python -m brain.neural
python -m studies.blind.score
python -m studies.future.score
python -m studies.encoders.score
python -m studies.discovery.run
python -m studies.reversals.run
python -m studies.reversals.links
python -m studies.reversals.direct
python -m studies.field.challenge
python -m studies.veto.experiment
python -m studies.psychometrics.generalizability
python -m studies.psychometrics.measurement
python -m studies.voices.correct
python -m studies.voices.revision
python -m studies.voices.randomized
```

Each linked study gives its own commands and data sources. The primary `new` runs exclude all target responses. The separate `known` runs allow target responses from the reference cohort. Use the same regime, history and held-out outcomes when comparing methods.
