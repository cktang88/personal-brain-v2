# Can earlier answers predict later judgments?

Of the original 458 test participants, 305 returned for the quantitative intuition study in the [Twin-2K-500 Mega Study](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500-Mega-Study). We joined on participant ID and scored 38 later self-reports about analytical and intuitive thinking, excluding the attention check. These 11,590 answers measure self-description. They do not establish how someone makes a real decision.

We kept the [planned interview](design.md), selected using the original development domains, and encoded the [new items](../../brain/followup_features.csv) without using follow-up ratings. At 16 answers, mean squared error (MSE) was **0.9960** for both the local learner and the wording prior after rounding. The gain of 0.00007 had a paired 95% interval of −0.0321 to 0.0333. With 2, 4, 8, 16, 32 and 64 answers, local MSE was 0.9761, 1.0083, 1.0007, 0.9960, 0.9711 and 0.9770. None of those gains over the prior reliably excluded zero.

## Direct comparison

We excluded the [earlier direct comparison](../blind/README.md) participants, took the first 192 eligible people and sampled six items per block with seed 8127. Four fresh agents using this session's default GPT-6-family model each received one disjoint 48-person packet without conversation history. Instructions limited them to the packet's 16 earlier ratings, question text and scales, with no lookup, prediction code or outcome labels. Each returned twelve expected ratings per person to one decimal place. We scored [these forecasts](forecasts.csv) against 2,304 later human answers.

| Forecast | MSE on 1–5 scale | Exact rating |
|---|---:|---:|
| Wording prior | 0.9243 | 40.9% |
| Selected local learner | 0.9573 | 41.1% |
| Direct model | **0.8927** | **42.1%** |
| Average of the two predictions | 0.9056 | 42.0% |
| Direct item means plus averaged individual deviations | 0.9046 | 41.8% |

The second blend uses the entire unlabeled prediction batch to estimate item means. It increased MSE by 0.0118 relative to direct prediction (95% interval −0.0021 to 0.0255). The simple average also failed to improve on the direct model. The comparison uses a subset of people and items, so its absolute errors cannot be compared directly to the 38-item results.

Run `python -m studies.future.score` from the checkout to reproduce [all metrics](results.json) with 3,000 participant bootstrap resamples. `python -m studies.future.panel` recreates the four packets under `/tmp`. Neither command calls an external language model. These forecasts capture one run. The exact model snapshot and pretraining exposure to public data are unknown.
