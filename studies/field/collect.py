"""A local, resumable rating protocol. No network, no external model or telemetry."""
import argparse
import csv
import hashlib
import json
import random
import secrets
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
# Normalized effect coordinates. The final two isolate different interactions.
OPERATORS = {
    "function": np.array([[-1,0,1,0,0], [-1,1,0,0,0], [1,-1,-1,1,0], [0,0,0,-1,1]]),
    "stimuli": np.kron(np.eye(3), [[-1.,1.]])
}


def bank_items(bank):
    with (HERE/f"{bank}.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    items = {}
    for v in rows:
        key = (v["domain"], int(v["replicate"])-1)
        if bank == "stimuli":
            start = 2 * ["choice","uncertainty","ornament"].index(v["axis"])
            parts = [v["left"], v["right"]]
        else:
            start = 0
            # Factorial order: plain, better outcome, extra, extra + better,
            # extra + better with direct functional dependence.
            parts = [" ".join(filter(None, [v["component"] if extra else "",
                                            v["improved" if better else "ordinary"],
                                            v["through" if functional else "other"]]))
                     for extra,better,functional in
                     [(0,0,0),(0,1,0),(1,0,0),(1,1,0),(1,1,1)]]
        for i, ending in enumerate(parts, start):
            items[key + (i,)] = v["prompt"] + " " + ending
    return items


def key_for(key):
    return "/".join(map(str,key))


def schedule(bank, token):
    """One exemplar per sitting, separating matched versions with other topics."""
    items = bank_items(bank)
    rng = random.Random(token + bank)
    domains = sorted({d for d,_,_ in items})
    rng.shuffle(domains)
    batches = []
    # The scoring protocol always predicts exemplar 2 from exemplar 1.
    for r in (0,1):
        by_domain = {d:[k for k in items if k[:2]==(d,r)] for d in domains}
        for block in by_domain.values():
            rng.shuffle(block)
        batches.append([k for group in zip(*by_domain.values(), strict=True) for k in group])
    return items, batches


def digest(bank):
    return hashlib.sha256((HERE/f"{bank}.csv").read_bytes()).hexdigest()


def dataset(folder, bank):
    items = bank_items(bank)
    names = sorted({d for d,_,_ in items})
    keys = sorted(items)
    rows = []
    tokens = set()
    for p in sorted(folder.glob(f"{bank}-*.json")):
        doc = json.loads(p.read_text())
        if doc["version"] != digest(bank) or doc["token"] in tokens:
            raise ValueError("Mixed stimuli versions or duplicate participant")
        if len(doc["ratings"]) != len(keys):
            continue
        tokens.add(doc["token"])
        rows.append([doc["ratings"][key_for(k)] for k in keys])
    if len(rows) < 4:
        raise ValueError("Too few complete human records to split training and test cohorts")
    x = np.asarray(rows, float).reshape(len(rows), len(names), 2, -1)
    if not np.isin(x, np.arange(1,8)).all():
        raise ValueError("Invalid rating")
    order = np.random.default_rng(7301).permutation(len(rows))
    cut = min(len(rows)-2, int(.7*len(rows)))
    return x, OPERATORS[bank], order[:cut], order[cut:], names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", choices=OPERATORS, default="function")
    parser.add_argument("--folder", type=Path, default=HERE/".responses")
    parser.add_argument("--resume", help="Anonymous session code")
    args = parser.parse_args()
    token = args.resume or secrets.token_hex(8)
    if len(token)!=16 or not all(c in "0123456789abcdef" for c in token):
        parser.error("Session code must have 16 hexadecimal characters")
    path = args.folder / f"{args.bank}-{token}.json"
    if args.resume:
        record = json.loads(path.read_text())
        if record["version"] != digest(args.bank):
            parser.error("Questionnaire changed since the previous session")
    else:
        print("Local research pilot. Ratings and a random code will be saved on this device.")
        print("Participation is optional. Stop at any point with q. Delete the file to withdraw.")
        print("No names, external model calls, sharing or uploads.")
        if input("Type consent to record ratings locally > ").strip().lower() != "consent":
            return
        record = dict(token=token, version=digest(args.bank), ratings={})
        path.parent.mkdir(parents=True, exist_ok=True)
    print(f"File {path}\nResume with --bank {args.bank} --resume {token}")
    items, batches = schedule(args.bank, token)
    for batch in batches:
        pending = [k for k in batch if key_for(k) not in record["ratings"]]
        if not pending:
            continue
        for key in pending:
            print("\n" + items[key])
            while True:
                answer = input("How much do you like this version? 1 dislike strongly, 4 neutral, 7 like strongly > ")
                if answer.strip().lower() == "q":
                    return
                if answer.strip() in set("1234567"):
                    break
            record["ratings"][key_for(key)] = int(answer)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record))
            tmp.chmod(0o600)
            tmp.replace(path)
        print("Sitting complete." if batch is batches[-1] else "First sitting complete. Resume later with your code.")
        return
    print("Both sittings are complete.")


if __name__ == "__main__":
    main()
