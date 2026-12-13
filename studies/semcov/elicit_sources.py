"""Relation estimates with the interview (source) questions themselves as targets.

    python -m studies.semcov.elicit_sources --model anthropic/claude-haiku-5.5

Lets every non-test block be held out during development. Wording only. Writes
sources_<panel>_<model>.json (Likert sources x sources) and
identity_sources_<panel>_<model>.json (identity x sources).
"""
import argparse
from pathlib import Path

from brain import identity, llm, relate
from brain.data import load

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="anthropic/claude-haiku-5.5")
    args = ap.parse_args()
    tag = args.model.split("/")[-1]
    for name in ("twin", "taste"):
        p = load(name)
        src = p.columns("source")
        items = list(zip(p.items.text, p.items.block))
        targets = [items[i] for i in src]
        r = relate.elicit(args.model, targets, targets)
        relate.save_links(HERE / f"sources_{name}_{tag}.json", r, p.items.index[src],
                          p.items.index[src], args.model)
        ri = relate.elicit(args.model, identity.items(name), targets)
        relate.save_links(HERE / f"identity_sources_{name}_{tag}.json", ri,
                          list(identity.DESCRIPTIONS[name]), p.items.index[src], args.model)
        print(name, r.shape, ri.shape, "cost $%.3f" % llm.USAGE.cost, flush=True)


if __name__ == "__main__":
    main()
