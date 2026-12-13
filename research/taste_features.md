# Response-blind features for the Young People Survey

[`taste_features.csv`](../brain/taste_features.csv) freezes one language model's judgments about the **questions**. I used the English `columns.csv` and the [published questionnaire and scale anchors](https://www.kaggle.com/datasets/miroslavsabo/young-people-survey) from Miroslav Sabo's 2013 Slovak survey. I assigned all entries before inspecting any response values or model scores. No individual data, demographics or response statistics went into the annotations. Prior exposure to this public survey during language model training cannot be excluded.

`item` uses the one-based questionnaire position, so `y76` remains `y76` after dropping categorical items. The 135 rows cover questions 1–73, 76–107, 110–132 and 134–140. Higher means faster music for y2, more enjoyment for genres, more interest for hobbies, **more fear** for y64–73 and stronger agreement for statements. `prior` is a model guess of the mean answer on the original 1–5 scale for the survey's setting, Slovak people ages 15–30 in 2013. It is a separate unpersonalized benchmark and may be wrong even about the direction of the majority.

## Coding a question

Read the high endpoint first. Give each relevant axis +2 for a central positive association, +1 for a secondary association, −1 or −2 for an opposing association of like strength, and 0 for no clear signal. A zero for technology in a romance question conveys no evidence about technology. Reserve negative values for a hypothesized tension or reversal. The last two channels capture aspects of wording and social expectations.

| CSV field | Positive direction |
| --- | --- |
| social | Seeking company and shared activities |
| status | Attending to image, standing or prestige |
| expressive | Performing or being visible to others |
| competitive | Striving to achieve or win |
| arousal | Preferring speed, stimulation or intensity |
| force | Interest in physical power or confrontation |
| novelty | Exploring unfamiliar options |
| autonomy | Choosing independently of norms or authority |
| aesthetic | Valuing artistic form, craft or design |
| analytical | Interest in explanations, reasoning or knowledge |
| technical | Interest in mechanisms, technology or equipment |
| nature | Affinity for the outdoors and living things |
| tradition | Engagement with heritage, customs or faith |
| popular | Orientation toward mainstream culture and trends |
| imaginative | Enjoyment of fantasy, invention or make-believe |
| sentiment | Connection to tender or emotionally moving material |
| care | Attending to others' welfare |
| distress | Experiencing negative emotions, worry or fear |
| caution | Avoiding risk or preparing for threats |
| discipline | Exercising restraint, persistence or responsibility |
| deliberation | Taking time to consider decisions or experiences |
| physical | Engaging with movement, fitness or bodily health |
| pleasure | Prioritizing recreation or immediate enjoyment |
| approval | An answer likely to present oneself favorably |
| emphasis | Strong, sweeping or absolute wording, as opposed to hedges |

For example, fear of heights (y67) has distress +2, caution +2 and arousal −2. Interest in adrenaline sports (y62) has arousal +2, caution −2, novelty +2, physical +2 and competitive +1. The opposite signs propose a relationship that can be tested on people. Neither annotation says whether a specific person fears heights or likes those sports.

For a new prompt, record its wording, scale, predicted mean and axis values before looking at labels. Retain the same axis order and scale. Avoid treating the dimensions as inferred personality traits. Several cultural associations are subjective, English translations can shift the interpretation, and related items such as shopping and shopping centres can make transfer easier. A gain from these features can reflect domain knowledge embedded by the annotator. Distinguish that from any gain due to observing one person's answers.
