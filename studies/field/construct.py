"""Single-person repertory-grid pilot. Inputs and predictions stay in memory."""
from itertools import combinations
import random

import numpy as np

from .collect import bank_items

VARIANTS = (1,3,4)  # B, D, E. Equal stated performance, different mechanisms.
PAIRS = tuple(combinations(range(3),2))


def triad(items, domain, replicate, rng):
    order = list(VARIANTS)
    rng.shuffle(order)
    print()
    for i,key in enumerate(order,1):
        print(f"{i}. {items[domain,replicate,key]}")
    return np.array([VARIANTS.index(i) for i in order])


def stop():
    print("Stopped. No inputs saved.")
    raise SystemExit(0)


def ask(question, choices):
    while True:
        out = input(question+"  ").strip().lower()
        if out=="q":
            stop()
        if out in choices:
            return out
        print("Choose",", ".join(choices),"or q.")


def describe(prompt):
    text=input(prompt+"  ").strip()
    if text.lower()=="q":
        stop()
    return text


def ratings(order):
    result=np.zeros(3)
    for j,key in enumerate(order,1):
        result[key]=int(ask(f"How much do you like version {j}? 1 strongly dislike to 7 strongly like",
                            tuple("1234567")))
    return result


def split(order,odd,preferred):
    scores=np.zeros(3)
    if odd!=0 and preferred!="tie":
        scores[order[odd-1]]=1 if preferred=="one" else -1
    return scores


def comparisons(values):
    return np.array([np.sign(values[i]-values[j]) for i,j in PAIRS])


def main():
    print("Local pilot. Compare designs using your own criteria. Nothing is recorded. q ends the session.")
    items=bank_items("function")
    rng=random.SystemRandom()
    domains=sorted({key[0] for key in items})
    rng.shuffle(domains)
    source=domains.pop()
    order=triad(items,source,0,rng)
    odd=int(ask("Which one stands apart from the other two in a way that matters to you? 1, 2, 3 or 0 for none",
                tuple("0123")))
    side="tie"
    if odd:
        describe("In your words, what do the other two share?")
        describe("How does the one that stands apart differ from them?")
        side=ask("Which side of that distinction do you prefer? one, pair or tie",("one","pair","tie"))
        describe("Give one circumstance where that preference could change.")
    # Freeze the elicited preference before collecting comparative ratings.
    scores=split(order,odd,side)
    predictions={"personal distinction":comparisons(scores),
                 "source ratings":comparisons(ratings(order)),
                 "prefer fewer parts":comparisons(np.array([1,0,0])),
                 "indifferent":np.zeros(3)}
    records=[]
    for domain in domains:
        order=triad(items,domain,1,rng)
        records.append(comparisons(ratings(order)))
    print("\nPredictions made before the three new domains. Lower loss is better.")
    target=np.asarray(records)
    print(f"Across nine comparisons, {int((target==0).sum())} were ties.")
    for name,prediction in predictions.items():
        print(f"{name:24s}  mean absolute order error {np.abs(target-prediction).mean():.3f}")
    print("The test transfers your grouping and preferred side. The free-text explanation is for reflection.")
    print("These nine comparisons share three examples. One session cannot validate a general rule.")


if __name__=="__main__":
    main()
