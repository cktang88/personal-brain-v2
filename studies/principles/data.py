"""Opening responses in PRISM. Construct assessment examples without target labels."""
from collections import defaultdict,Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
from hashlib import sha256

import numpy as np
from brain.data import fetch

HERE=Path(__file__).resolve().parent
BASE="https://huggingface.co/datasets/HannahRoseKirk/prism-alignment/resolve/18ab5cfb37456f4ec8cbc00212ce54cf7b1239f6/"
FILES={"prism.jsonl":(BASE+"conversations.jsonl","55ec67a194ca59d567b57acaeab813cb30abe801e73f9e495597a77ab674d638"),
       "prism-survey.jsonl":(BASE+"survey.jsonl","076f2c9492ead60c1268a30c00f049f20a798528d62ca877eee600b12245f513"),
       "prism-meta.jsonl":(BASE+"metadata.jsonl","4030dd8f71c83112bfe069e589c971efb4c6819cdeb05dea98873724ccacf0e9")}

def rows(name):
    with fetch(name,FILES).open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def key(x):
    return sha256(("prism-transfer-8195"+x).encode()).hexdigest()


def normalize(x):
    return re.sub(r"\W+"," ",x.casefold()).strip()


def scrub(x):
    return re.sub(r"\s+"," ",re.sub(r"https?://\S+|[\w.+-]+@[\w.-]+|\b\d{7,}\b","[removed]",x)).strip()


@dataclass
class Case:
    group:str
    prompt:str
    replies:list
    models:list
    explanation:list
    scores:np.ndarray
    history:list
    stated:np.ndarray
    start:str
    source_groups:list


def collect():
    restricted=set()
    for r in rows("prism-meta.jsonl"):
        if not r["en_flag"] or r["pii_flag"] or r["moderation_flag"]["flagged"]:
            if r["column_id"]=="system_string":
                restricted.add(("system",r["user_id"]))
            if r["conversation_id"]:
                restricted.add(("chat",r["conversation_id"]))
    surveys={r["user_id"]:r for r in rows("prism-survey.jsonl")}
    chats=defaultdict(list)
    for r in rows("prism.jsonl"):
        chats[r["user_id"]].append(r)
    def available(r):
        return ("chat",r["conversation_id"]) not in restricted
    def openers(r):
        a=[v for v in r["conversation_history"] if v["turn"]==0 and v["role"]=="model"]
        return sorted(a,key=lambda v:key(v["content"]))
    examples=[]
    all_train=[]
    for who,history in sorted(chats.items(),key=lambda kv:key(kv[0])):
        history.sort(key=lambda r:r["generated_datetime"])
        person=surveys[who]
        assert person["consent"].startswith("Yes")
        prior=person["system_string"] if ("system",who) not in restricted else ""
        nums=np.array([person["stated_prefs"][k] for k in ("values","creativity","fluency",
                                "factuality","diversity","safety","personalisation","helpfulness")],float)
        last=history[-1]
        rows_person=[]
        for i,r in enumerate(history):
            if not available(r):
                continue
            source=[s for s in history[:i] if s["conversation_type"]!=r["conversation_type"]
                    and available(s) and normalize(s["opening_prompt"])!=normalize(r["opening_prompt"])][-3:]
            a=openers(r)
            if len(a)<2 or len(set(normalize(v["content"]) for v in a))!=len(a):
                continue
            evidence=[scrub(prior or "")]+[scrub(s["open_feedback"] or "") for s in source]
            previous=[(s["opening_prompt"],openers(s)) for s in source]
            case=Case(r["conversation_type"],scrub(r["opening_prompt"]),[scrub(v["content"]) for v in a],
                      [v["model_name"] for v in a],evidence,np.array([v["score"] for v in a],float),
                      previous,nums,r["generated_datetime"],[s["conversation_type"] for s in source])
            rows_person.append(case)
            if (r==last and len(source)>=2 and 10<=sum(len(e.split()) for e in evidence)<=225 and
                len(case.prompt)<=720 and sum(map(len,case.replies))<=2600):
                examples.append((who,case))
        all_train.append((who,rows_person))
    return examples,all_train


if __name__=="__main__":
    z,a=collect()
    print(len(z),len(a),Counter(x.group for _,x in z),Counter(len(x.replies) for _,x in z))
    print(np.percentile([sum(map(len,x.explanation)) for _,x in z],[5,50,95]))


def panel():
    cases,all_people=collect()
    distinct=set()
    hold=[]
    for who,c in cases:
        prompt=normalize(c.prompt)
        if prompt in distinct:
            continue
        distinct.add(prompt)
        hold.append((who,c))
        if len(hold)==288: break
    assert len(hold)==288
    reserved=set(who for who,c in hold)
    all_other=[c for who,items in all_people if who not in reserved for c in items
               if normalize(c.prompt) not in distinct]
    return [c for who,c in hold],all_other
