"""A short replay on real people, or an in-memory local interview."""
import argparse

import numpy as np

from .data import ROOT, load
from .neural import Portable


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--panel", choices=["twin", "taste"], default="twin")
    args.add_argument("--interview", action="store_true", help="Answer 16 prompts, with no saving")
    args.add_argument("--neural", action="store_true", help="Try the small neural baseline")
    opts = args.parse_args()
    name = opts.panel
    model = "encoder" if opts.neural else "linear"
    encoder = Portable.read(ROOT / f"results/{name}_{model}.npz")
    panel = load(name)
    ix = panel.items.index.get_indexer(encoder.probes)
    target = panel.columns("test")
    items = panel.semantics().iloc[target]
    if opts.interview:
        print("16 local questions. No responses saved. Use 1 (strongly disagree) to 5 (strongly agree).")
        h = []
        for text in panel.items.text.iloc[ix]:
            answer = input(text + "  [1-5, q to quit] ").strip()
            while answer not in set("12345q"):
                answer = input("Enter 1 to 5 or q > ").strip()
            if answer == "q":
                return
            h.append(int(answer))
        state = encoder.encode(h)
        pred = encoder.predict(state, items)
        print(f"\n{len(state)} coordinates. Estimated ratings on a 1–5 scale, not verified beliefs.")
        for j in np.argsort(-np.abs(pred-items.prior.to_numpy()))[:8]:
            print(f"{pred[j]:.2f} (prior {items.prior.iloc[j]:.2f})  {panel.items.text.iloc[target[j]]}")
    else:
        people = panel.people("test")
        h = panel.answers[np.ix_(people, ix)]
        state = encoder.encode(h)
        pred = encoder.predict(state, items)
        truth = panel.answers[np.ix_(people, target)]
        print(f"{name} / {model}   {len(people)} people × {len(target)} targets")
        print(f"16 probes → {state.shape[1]} coordinates. Errors averaged within person first.")
        for label,y in (("wording prior", items.prior.values),("personalized", pred)):
            print(f"{label:<16} MSE {np.nanmean(np.nanmean((truth-y)**2,1)):.5f}")


if __name__ == "__main__":
    main()
