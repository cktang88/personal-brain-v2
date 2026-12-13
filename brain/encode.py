"""Optional frozen sentence encoder. Only questionnaire text goes to this local model."""
import hashlib
from pathlib import Path

import numpy as np

from .data import fetch, load

BASE = ("https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/"
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41/")
FILES = {"minilm.onnx": (BASE + "onnx/model.onnx",
                          "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
         "tokenizer.json": (BASE + "tokenizer.json",
                            "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037")}


def encode(texts):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(fetch("tokenizer.json", FILES)))
    tok.enable_padding()
    tok.enable_truncation(max_length=256)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    net = ort.InferenceSession(str(fetch("minilm.onnx", FILES)), opts,
                               providers=["CPUExecutionProvider"])
    result = []
    for i in range(0, len(texts), 32):
        batch = tok.encode_batch(texts[i:i+32])
        ids = np.array([x.ids for x in batch], dtype=np.int64)
        mask = np.array([x.attention_mask for x in batch], dtype=np.int64)
        h = net.run(None, {"input_ids": ids, "attention_mask": mask,
                           "token_type_ids": np.zeros_like(ids)})[0]
        pooled = (h * mask[:, :, None]).sum(1)
        result.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
    return np.vstack(result)


def vectors(panel, rebuild=False):
    texts = panel.items.text.tolist()
    digest = hashlib.sha256("\n".join(texts).encode()).hexdigest()
    path = Path(__file__).with_name(panel.name + "_vectors.npz")
    if rebuild:
        np.savez_compressed(path, values=encode(texts).astype("float32"), digest=digest)
    with np.load(path) as data:
        if data["digest"].item() != digest:
            raise ValueError("Item wording changed. Run python -m brain.encode.")
        return data["values"].astype(float)


if __name__ == "__main__":
    for name in ("twin", "taste"):
        print(name, vectors(load(name), rebuild=True).shape)
