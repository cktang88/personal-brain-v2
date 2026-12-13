"""Optional reproduction of the Qwen3 comparison on CPU. Only item text is encoded."""
from hashlib import sha256, file_digest
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np

from brain.data import CACHE, load
from brain.model import unit

QWEN = ("https://huggingface.co/onnx-community/Qwen3-Embedding-0.6B-ONNX/resolve/"
        "c25a394dd583836952667c12f008335071b3f43d/")
HASH = {"tokenizer.json": "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
        "onnx/model_fp16.onnx": "f376cf065d912675dd559270e19361367ebc28c938b9811dd61d5834c78d0834",
        "onnx/model_fp16.onnx_data": "06fbfded30166e3a33fe5252d7002ed1c370a4ec1bf45aba778cdf6cf7d31439"}
HERE = Path(__file__).parent


def get_file(key):
    path = CACHE / "qwen" / Path(key).name
    path.parent.mkdir(parents=True, exist_ok=True)
    src = path
    if not path.exists():
        src = path.with_suffix(".tmp"+path.suffix)
        with urlopen(QWEN+key,timeout=180) as stream, src.open("wb") as f:
            copyfileobj(stream, f)
    with src.open("rb") as f:
        if file_digest(f,"sha256").hexdigest()!=HASH[key]:
            raise ValueError("Unexpected download for "+key)
    if src!=path:
        src.replace(path)
    return path


class Qwen:
    def __init__(self):
        from tokenizers import Tokenizer
        import onnxruntime as rt
        self.tok = Tokenizer.from_file(str(get_file("tokenizer.json")))
        self.tok.enable_padding(direction="left",pad_id=self.tok.token_to_id("<|endoftext|>"),
                                pad_token="<|endoftext|>")
        options = rt.SessionOptions()
        options.intra_op_num_threads = 4
        get_file("onnx/model_fp16.onnx_data")
        self.model = rt.InferenceSession(str(get_file("onnx/model_fp16.onnx")),options,
                                         providers=["CPUExecutionProvider"])
        self.names = [x.name for x in self.model.get_inputs()]

    def __call__(self, texts, batch_size=32):
        order = np.argsort([len(x) for x in texts])
        result = []
        for start in range(0,len(texts),batch_size):
            batch = self.tok.encode_batch([texts[j] for j in order[start:start+batch_size]])
            ids = np.array([x.ids for x in batch],dtype=np.int64)
            mask = np.array([x.attention_mask for x in batch],dtype=np.int64)
            feed = dict(input_ids=ids,attention_mask=mask,position_ids=np.maximum(mask.cumsum(1)-1,0))
            # The decoder export requires a zero-length key/value cache even
            # for a single forward pass over independent statements.
            for name in self.names:
                if name.startswith("past_key_values."):
                    feed[name] = np.empty((len(batch),8,0,128), dtype=np.float16)
            h = self.model.run(["last_hidden_state"],feed)[0]
            assert np.all(mask[:,-1]==1)
            result.append(h[:,-1].astype(float))
        z = unit(np.vstack(result)[np.argsort(order)])
        if not np.isfinite(z).all() or z.shape!=(len(texts),1024):
            raise ValueError("Invalid embeddings")
        return z


def text_hash(panel):
    return sha256("\n".join(panel.items.text).encode()).hexdigest()


def main():
    net = Qwen()
    # Compare to the checkpoint's published dot products using its example.
    stem = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
    v = net([stem+"What is the capital of China?", stem+"Explain gravity",
             "The capital of China is Beijing.",
             "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun."])
    print("Checkpoint verification",v[:2]@v[2:].T,flush=True)
    np.testing.assert_allclose(v[:2]@v[2:].T,[[.76456,.14143],[.13550,.59995]],atol=.03)
    for name in ("twin","taste"):
        p = load(name)
        texts = p.items.text.tolist()
        a = net(texts)
        print(name,"raw",a.shape,flush=True)
        # A signed representation, keeping the wording constant and reversing
        # endorsement. These strings describe endpoints, never human labels.
        b = net(["I strongly agree with this statement: "+x for x in texts])
        c = net(["I strongly disagree with this statement: "+x for x in texts])
        np.savez_compressed(HERE/f"{name}.npz",raw=a.astype("f"), signed=unit(b-c).astype("f"),
                            digest=text_hash(p))


if __name__=="__main__":
    main()
