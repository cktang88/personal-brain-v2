# Does a stronger language encoder help?

[MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) is a reasonable inexpensive sentence-similarity baseline. Its standard truncation at 256 word pieces did not bind here. Including the special tokens, the longest input was 40 tokens on Twin and 23 on the Young People Survey. This test says little about extended arguments, code or stories.

For [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), we used the [FP16 ONNX export](https://huggingface.co/onnx-community/Qwen3-Embedding-0.6B-ONNX), left padding, final token pooling and unit normalization. [The encoder](encode.py) checks a retrieval example against the published similarity scores. For a symmetric item comparison we embedded each statement without a query instruction. A second treatment subtracts the embedding of an explicit disagreement from that of an explicit agreement with the same sentence. These are strings used to represent items. All scored answers are human.

We changed only the question representation in the linear [portable estimator](../../brain/neural.py). Keep the same wording prior, people, interview planned on development topics, regularization, training responses and held-out topics. Thus even the generic encoders benefit from the shared interview design and a prior written by a language model. A separate sweep of hyperparameters for each encoder could give different results.

| Representation | Twin MSE, 458 people | Young People Survey MSE, 250 people |
|---|---:|---:|
| Wording prior | 1.3021 | 1.3920 |
| MiniLM, 384 dimensions | 1.2756 | 1.3819 |
| Qwen3, 1,024 dimensions | 1.2616 | 1.3786 |
| Qwen3 agreement minus disagreement | 1.2620 | 1.3888 |
| Signed annotations | 1.2371 | 1.3224 |

At sixteen prompts Qwen3 lowered error relative to MiniLM by 0.01394 [0.00977, 0.01793] on Twin and 0.00335 [−0.00018, 0.00698] on taste. The paired 95% intervals resample people and hold the item sets fixed. Both generic encoders lost to signed annotations. The data do not decide whether specialized fine-tuning or larger encoders would close that gap. [Results at four budgets](results.json) and the [next test of feature discovery](../discovery/README.md).

Run the scoring comparison with the checked-in vectors from the root. To regenerate the vectors separately, run the last three commands. This downloads about 1.3 GB of model files to the local cache. Only item text is embedded and inference runs on the CPU.

```sh
OPENBLAS_NUM_THREADS=1 python -m studies.encoders.score
python -m pip install onnxruntime==1.23.2 tokenizers==0.22.2
python -m brain.encode
python -m studies.encoders.encode
```
