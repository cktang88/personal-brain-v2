"""Generate label-free packets for a direct language-model comparison."""
import numpy as np

from brain.data import BLOCKS, load


def sample(panel):
    rng = np.random.default_rng(41011)
    questions = rng.permutation(panel.columns("source"))[:16]
    targets = np.concatenate([rng.choice(np.flatnonzero(panel.items.block == d), size=3, replace=False)
                              for d in BLOCKS[panel.name]["test"]])
    return panel.people("test")[:96], questions, targets


def packets():
    panel = load("twin")
    people, questions, targets = sample(panel)
    header = """Predict survey ratings for adults in the US. Only use the answers supplied.
Each row begins with a profile key, followed by 16 answers in the input order below.
All provided answers run from 1 (strongly disagree) to 5 (strongly agree).
Give twelve point predictions of expected rating per person. Use one decimal place.
Minimize expected squared error. Consider scale use, strength of evidence, latent values,
the direction of each statement and how uncertain you are. Shrink uncertain inferences.
Report everything on a 1 to 5 scale. Outputs 1-3 are importance (1 not important, 5 highly
important, rescaled from a nine-point question), 4-9 agreement, 10-12 policy support
(1 strongly oppose, 5 strongly support). Respond with CSV, no header, profile key then
the twelve numbers. No explanations.
INPUT_ORDER
"""
    for i, j in enumerate(questions, 1):
        header += f"{i}. {panel.items.text.iloc[j]}\n"
    header += "OUTPUT_ORDER\n"
    for i, j in enumerate(targets, 1):
        header += f"{i}. {panel.items.text.iloc[j]}\n"
    for part in (0, 1):
        yield header + "PROFILES\n" + "".join(
            f"p{i:02}," + ",".join(str(int(x)) for x in panel.answers[people[i], questions]) + "\n"
            for i in range(part * 48, (part + 1) * 48))


if __name__ == "__main__":
    from pathlib import Path
    for i, packet in enumerate(packets()):
        Path(f"/tmp/packet{i}.txt").write_text(packet)
