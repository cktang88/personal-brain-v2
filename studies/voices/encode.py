"""Local encoding of the three open responses. No identifying text leaves the machine."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from brain.data import CACHE, fetch
from brain.encode import FILES

HERE = Path(__file__).resolve().parent
KEYS = ["QID268_TEXT","QID269_TEXT","QID270_TEXT"]  # ideal, ought, actual
PATH = CACHE/"narratives.npz"


def texts():
    data = pd.read_csv(fetch("twin.csv"),usecols=["pid",*KEYS])
    assert data.pid.is_unique and not data[KEYS].isna().any().any()
    return data[KEYS].to_numpy(str)


def fingerprint(x):
    return hashlib.sha256("\0".join(x.flatten()).encode()).hexdigest()


def embed(x):
    from tokenizers import Tokenizer
    import onnxruntime as ort
    from brain.model import unit
    tok = Tokenizer.from_file(str(fetch("tokenizer.json",FILES)))
    tok.enable_truncation(max_length=256)
    options = ort.SessionOptions()
    options.intra_op_num_threads=3
    model = ort.InferenceSession(str(fetch("minilm.onnx",FILES)),options,
                                  providers=["CPUExecutionProvider"])
    # Use windows for the few answers exceeding the encoder limit.
    parts, owner = [], []
    for i,encoded in enumerate(tok.encode_batch(x.flatten().tolist())):
        for part in [encoded,*encoded.overflowing]:
            owner.append(i)
            parts.append(part.ids)
    order = np.argsort([len(z) for z in parts])
    out = np.zeros((x.size,384))
    for start in range(0,len(order),32):
        indices = order[start:start+32]
        n = max(len(parts[k]) for k in indices)
        ids = np.zeros((len(indices),n),dtype=np.int64)
        for r,k in enumerate(indices):
            ids[r,:len(parts[k])] = parts[k]
        mask = (ids!=0).astype(np.int64)
        h = model.run(None,dict(input_ids=ids,attention_mask=mask,token_type_ids=np.zeros_like(ids)))[0]
        np.add.at(out,np.array(owner)[indices],(h*mask[:,:,None]).sum(1))
        if start%1024==0:
            print(start,len(parts),flush=True)
    return unit(out).reshape(*x.shape,384)


def representations():
    x = texts()
    if not PATH.exists():
        np.savez_compressed(PATH,vectors=embed(x).astype(np.float32),digest=fingerprint(x))
    with np.load(PATH,allow_pickle=False) as data:
        assert data["digest"].item()==fingerprint(x)
        return data["vectors"].astype(float)


if __name__=="__main__":
    print(representations().shape)
