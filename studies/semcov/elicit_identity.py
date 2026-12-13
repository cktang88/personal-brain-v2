"""Ask a language model how identity variables correlate with each dev and test question.

    python -m studies.semcov.elicit_identity --model anthropic/claude-haiku-5.5

Wording and codings only. Writes identity_<panel>_<model>.json (identity x targets).
"""
import argparse
from pathlib import Path

import numpy as np

from brain import identity, llm, relate
from brain.data import load

HERE = Path(__file__).parent


def path(panel, model):
    return HERE / f"identity_{panel}_{model.split('/')[-1]}.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="anthropic/claude-haiku-5.5")
    args = ap.parse_args()
    for name in ("twin", "taste"):
        p = load(name)
        tgt = np.r_[p.columns("dev"), p.columns("test")]
        items = list(zip(p.items.text, p.items.block))
        r = relate.elicit(args.model, identity.items(name), [items[i] for i in tgt])
        print(name, r.shape, "unparsed", int(np.isnan(r).sum()), "cost $%.3f" % llm.USAGE.cost)
        relate.save_links(path(name, args.model), r, list(identity.DESCRIPTIONS[name]),
                          p.items.index[tgt], args.model)


if __name__ == "__main__":
    main()
