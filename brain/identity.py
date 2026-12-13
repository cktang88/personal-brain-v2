"""Identity and circumstance questions (party, age, sex, education, ...) as interview items.

People often answer attitude questions from who they are rather than by reasoning about
each item. These variables are ordinary multiple-choice questions in both public panels,
so an interview may ask them like any other question. Each is coded numerically and
described so that a language model can reason about it from its wording alone.
"""

from __future__ import annotations

from functools import cache
from zipfile import ZipFile

import pandas as pd

from .data import fetch

#: name -> description with its numeric coding, per panel
DESCRIPTIONS = {
    "twin": {
        "party_dem": "Political party (-1 = Republican, 0 = Independent or other, 1 = Democrat)",
        "liberal": "Political views (1 = very conservative, 3 = moderate, 5 = very liberal)",
        "age": "Age group (1 = 18-29, 2 = 30-49, 3 = 50-64, 4 = 65 or older)",
        "female": "Sex (0 = male, 1 = female)",
        "education": "Education (1 = less than high school ... 5 = college graduate, "
                     "6 = postgraduate)",
        "income": "Family income (1 = under $30,000 ... 5 = $100,000 or more)",
        "attendance_never": "Religious service attendance (1 = more than weekly ... 6 = never)",
        "white": "Race is White (1 = yes, 0 = no)",
        "black": "Race is Black (1 = yes, 0 = no)",
        "hispanic": "Race or origin is Hispanic (1 = yes, 0 = no)",
        "married": "Currently married (1 = yes, 0 = no)",
        "household": "Household size (1 to 5 or more people)",
        "south": "Lives in the US South (1 = yes, 0 = no)",
    },
    "taste": {
        "age": "Age in years (15 to 30)",
        "female": "Gender (0 = male, 1 = female)",
        "education": "Highest education (1 = currently in primary school, 2 = primary, "
                     "3 = secondary, 4 = bachelor, 5 = masters, 6 = doctorate)",
        "only_child": "Is an only child (1 = yes, 0 = no)",
        "city": "Grew up in a city rather than a village (1 = city, 0 = village)",
        "flats": "Grew up in a block of flats rather than a house (1 = flats, 0 = house)",
        "siblings": "Number of siblings (0 to 10)",
    },
}


@cache
def _table(name: str) -> pd.DataFrame:
    if name == "twin":
        f = pd.read_csv(fetch("twin.csv"), low_memory=False,
                        usecols=["QID11", "QID12", "QID13", "QID14", "QID15", "QID17", "QID19",
                                 "QID20", "QID21", "QID22", "QID23"])
        t = pd.DataFrame({
            "party_dem": f.QID20.map({1: -1, 2: 1, 3: 0, 4: 0}),
            "liberal": f.QID22, "age": f.QID13, "female": (f.QID12 == 2) * 1,
            "education": f.QID14, "income": f.QID21, "attendance_never": f.QID19,
            "white": (f.QID15 == 1) * 1, "black": (f.QID15 == 2) * 1,
            "hispanic": (f.QID15 == 4) * 1, "married": (f.QID17 == 1) * 1,
            "household": f.QID23, "south": (f.QID11 == 3) * 1,
        })
    elif name == "taste":
        with ZipFile(fetch("taste.zip")) as z:
            r = pd.read_csv(z.open("responses.csv"), encoding="cp1252")
        edu = {"currently a primary school pupil": 1, "primary school": 2, "secondary school": 3,
               "college/bachelor degree": 4, "masters degree": 5, "doctorate degree": 6}
        yes = {"yes": 1, "no": 0}
        t = pd.DataFrame({
            "age": r["Age"], "female": r["Gender"].map({"female": 1, "male": 0}),
            "education": r["Education"].map(edu), "only_child": r["Only child"].map(yes),
            "city": r["Village - town"].map({"city": 1, "village": 0}),
            "flats": r["House - block of flats"].map({"block of flats": 1, "house/bungalow": 0}),
            "siblings": r["Number of siblings"],
        })
    else:
        raise ValueError(name)
    return t[list(DESCRIPTIONS[name])].astype(float)


def table(name: str) -> pd.DataFrame:
    """Identity variables, one row per panel respondent in panel order (NaN if missing)."""
    return _table(name).copy()


def items(name: str) -> list[tuple[str, str]]:
    """(description, block) pairs for prompting, block 'identity'."""
    return [(text, "identity") for text in DESCRIPTIONS[name].values()]
