# Direct prediction from the same 16 answers

A direct language model had lower mean squared error (MSE) than the local learner on this small [Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500) comparison. The difference was **0.0511** in its favor, with a paired 95% interval of 0.0039 to 0.0991 across people.

[The sampler](prompts.py) took the first 96 people in the existing test split. Seed 41011 selected 16 random source questions and three targets each from values, minimalism, individualism and public policy. Both methods used the same 16 answers per person. The local learner also used its frozen question annotations and source-response structure from 1,300 other people. It received no target responses.

Two fresh agents using this session's default GPT-6-family model each received a disjoint packet of 48 profiles, without prior conversation history. Each was instructed to read only its packet, use no lookup or prediction code, and return twelve expected ratings per profile to one decimal place. Packets included the question text, scales and source answers, with target labels withheld. [The frozen predictions](forecasts.csv) are model outputs. All 1,152 scored answers came from humans.

| Forecast | MSE | Exact rating | Matched assignment |
|---|---:|---:|---:|
| Wording prior | 1.3422 | 24.8% | 50.0% |
| Personal fit without reference answers | 1.2854 | 26.0% | 54.2% |
| Selected local learner | 1.2415 | 28.5% | 70.8% |
| Direct model | **1.1904** | **29.2%** | 56.3% |

MSE uses ratings rescaled to 1–5. Exact ratings use each item's original response grid. Assignment asks which forecast belongs to whom in 48 pairs matched on response mean and spread, after removing within-domain level shifts. This secondary diagnostic has wide intervals. Replacing both methods' question averages with the same prior narrowed the MSE gap to 0.0188, motivating the [later-wave experiment](../future/README.md).

Run `python -m studies.blind.score` from the checkout to reproduce [the scores](results.json) and 3,000-resample participant intervals. `python -m studies.blind.prompts` regenerates the two input packets under `/tmp`. Neither command calls an external language model. The archived comparison represents one run. The exact model snapshot and pretraining exposure to public data are unknown.
