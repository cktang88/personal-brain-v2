# A response-blind codebook for new questions

[The frozen CSV](../brain/twin_features.csv) contains model judgments about 195 **items**. It contains no estimates about any named person. A language model (the coding agent) read the English question stems, row text, answer anchors and instructions from the [Twin-2K-500 catalog](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500/blob/f883165a3026fde855dfd448e0cd16443ab257b6/question_catalog_and_human_response_csv/question_catalog.json) and manually assigned the scores in a single pass. The annotator saw the wording of all domains, including evaluation domains. It did not consult response files, item means, associations or prediction results to set the scores. Prior exposure of a pretrained model to public survey content cannot be excluded. The CSV freezes these judgments so replication needs no model call.

The purpose is to give a learner an explicit hypothesis about **what agreeing with an unfamiliar item would imply**. For example, enjoying new solutions and finding learning unexciting both concern thinking. Their opposite signs on openness and persistence encode a possible reversal that topical similarity might miss. Feeling sad with a friend and being able to identify a friend's sadness have distinct features. Only observed human responses can establish whether these distinctions improve prediction.

## Reading the table

* Join on the full `item` key from `csv_columns`. Blocks 234, 238 and 287 have reordered or nonconsecutive suffixes.
* `prior` is a rough guess at the average endorsement by US adults, in points on a 1–5 scale. It is a model forecast, separate from the signed features. A higher response means more agreement, importance or support. For values (QID29), convert a 1–9 rating to 1–5 by taking `1 + (rating - 1) / 2`. The prior takes account of instructions to spread out ratings. It should be scored as a stand-alone baseline when testing transfer. A model can exploit a good mean guess without learning anything personal.
* The other columns are sparse judgments. A **+2** indicates a focal association of endorsement with the positive pole, **+1** a secondary association, **0** no proposed direction. Negative scores point toward the opposite pole at the same strengths. Zero can also mean ambiguity. Magnitudes are ordinal judgments. Neither the axes nor their units have been psychometrically validated.

| Column | Higher responses suggest or express | Opposite pole |
|---|---|---|
| approval | A socially flattering self-description or virtue | An unflattering admission |
| scope | An absolute, frequent, demanding or intense claim | A hedge such as “can sometimes” |
| sociability | Outgoing behavior or enjoyment of company | Reserve, social withdrawal |
| warmth | Care, generosity, cooperation, trust | Hostility, indifference |
| diligence | Reliability, effort, follow-through | Neglect, distractibility |
| distress | Negative mood, worry, tension | Calm, emotional stability |
| openness | Imagination, intellectual or artistic curiosity | Disinterest in new ideas |
| agency | Self-confidence, decisiveness or clarity of self | Doubt, uncertain identity |
| resonance | Emotional responsiveness to others or stimuli | Emotional detachment |
| insight | Ability to read others' states | Difficulty reading them |
| persistence | Willingness to sustain mental effort | Avoiding demanding thought |
| structure | Order, predictability, desire for closure | Tolerance for disorder or ambiguity |
| exploration | Stimulation, variety, adventure | Avoiding novelty or risk |
| independence | Self-reliance, a distinct path | Deference to a group |
| tradition | Duty, established norms, family obligation | Challenging conventions |
| achievement | High standards, striving, maximizing | Settling for less |
| competition | Winning, dominance, relative rank | Rejecting rivalry |
| image | Display, distinction, admiration | Modesty, avoiding display |
| consumption | Acquisition, material enjoyment | Limiting possessions |
| aesthetics | Attention to art, visual appeal or design | Little interest in aesthetics |
| justice | Inclusion, access, egalitarian provision | Exclusion or hierarchy |
| environment | Concern for resources and environmental harm | Disregard for environmental costs |
| public_action | Public provision or regulation | Private substitutes for public provision |

These are contestable readings, especially in policy questions. An individual may endorse the same proposal for entirely different reasons. A signed feature never establishes their motivation. Some axes have limited coverage, e.g. `public_action` occurs only among policy items. A learner trained without that domain has no direct evidence about variation on that axis. Use care with any standardization of zero-variance columns.

## Adding an item before collecting answers

1. Keep the stem, answer anchors and framing together. Pick a stable unique ID. Map more endorsement to larger numbers, or specify a different orientation explicitly and adapt the scores.
2. Estimate the average endorsement for the relevant population without looking at any answers. Use the midpoint if there is no defensible directional guess and flag this assumption in the experiment notes.
3. Start with zeros. Read the statement as a strong endorsement, then mark central implications with magnitude 2 and plausible secondary cues with magnitude 1. Reverse signs when the wording reverses the implication. Score approval and scope separately. Avoid assigning a trait just because the question mentions that topic.
4. Save the row and version the table before scoring. Keep only the chosen signed columns in the feature vector, in the same order. Keep the prior separate. Compare forecasts against that prior and against a response-style adjustment. If repeated annotation is possible, use independent raters to audit sensitivity.

For example, “I enjoy changing my plans to try something unfamiliar” might have a prior of 3.2, exploration +2, openness +1 and structure −1, with zeros elsewhere. This illustrates the annotation procedure. It supplies no human evidence.

## Reproduction details

The catalog was distributed by LLM-Digital-Twin under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) with the [Twin-2K-500 paper](https://arxiv.org/abs/2505.17479). The CSV adds annotations keyed to the original item IDs. It uses all rows of QIDs 25, 26, 29, 35, 232, 235, 233, 234, 237, 238, 239 and 287 in catalog order.

| File | SHA-256 |
|---|---|
| question_catalog.json | `e72e305f0c7c83bb990e97de4c0cf2c718ead18cc197239b7feeb354c9ac1bef` |
| twin_features.csv | `c6bf806ef506ccc34885cdd33222ea6236062577cc5dc835d29c2cd972f56760` |

## Quantitative intuition follow-up

[The follow-up annotations](../brain/followup_features.csv) reuse the same 23 axes and 1–5 prior for 38 additional statements from the same cohort. The annotator read only the first two logical CSV rows of `quantitative_intuition.csv`, containing item IDs and question wording. The table covers Q20_1 through Q20_20 excluding the Q20_9 attention check, followed by Q1_1 through Q1_19. Higher ratings express stronger agreement. These items measure self-reported habits and confidence in quantitative reasoning and intuition. Predicting a person's agreement with them does not establish the ability to predict their decisions or assess their actual numerical skill. The frozen file's SHA-256 is `b5aa08cdf11be331ed5f733031aa351ad649b8503d3123505c8f25446ec78fee`.
