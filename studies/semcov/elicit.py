"""Ask a language model how answers to question pairs correlate. Question wording only.

    python -m studies.semcov.elicit --model anthropic/claude-haiku-5.5

Writes studies/semcov/links_<panel>_<model>.json: interview (source) questions x
dev and test questions. No responses from any person are included in a prompt.
"""
import argparse
from pathlib import Path

import numpy as np

from brain import llm, relate
from brain.data import load

HERE = Path(__file__).parent


def path(panel, model):
    return HERE / f"links_{panel}_{model.split('/')[-1]}.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="anthropic/claude-haiku-5.5")
    ap.add_argument("--panels", default="twin,taste")
    ap.add_argument("--limit", type=int, default=None, help="only the first N targets (trial)")
    args = ap.parse_args()
    for name in args.panels.split(","):
        p = load(name)
        src = p.columns("source")
        tgt = np.r_[p.columns("dev"), p.columns("test")][: args.limit]
        items = list(zip(p.items.text, p.items.block))
        r = relate.elicit(args.model, [items[i] for i in src], [items[i] for i in tgt])
        print(name, r.shape, "unparsed", int(np.isnan(r).sum()), "cost so far $%.3f" % llm.USAGE.cost,
              flush=True)
        if args.limit is None:
            relate.save_links(path(name, args.model), r, p.items.index[src], p.items.index[tgt],
                              args.model)


if __name__ == "__main__":
    main()
