"""Localisation metric: Rwandan-context entities vs foreign ones.

  score = rwandan_hits / (rwandan_hits + foreign_hits)   (in [0,1]; None if no hits)

A generic base model reaches for foreign examples (pizza, dollars, John) -> low score;
a localised fine-tuned model uses Rwandan ones (ibirayi, RWF, Rwandan names) -> high score.
EXTEND these lists from REB materials + everyday usage; this is a documented starter.
Principle: HONEST-E (a task-appropriate metric, defined explicitly).
"""

from __future__ import annotations
import re

RWANDAN_ENTITIES = [
    "rwf",
    "amafaranga",
    "ifaranga",
    "ibirayi",
    "ubugali",
    "umuceri",
    "ibishyimbo",
    "amasaka",
    "ikawa",
    "icyayi",
    "inyanya",
    "urutoki",
    "ibitoki",
    "amata",
    "kigali",
    "huye",
    "musanze",
    "rubavu",
    "nyagatare",
    "rwanda",
    "ikiyaga cya kivu",
    "nyungwe",
    "muhanga",
    "mukamana",
    "uwimana",
    "habimana",
    "niyonsenga",
    "ishimwe",
    "keza",
    "shema",
    "mahoro",
    "iradukunda",
    "umudugudu",
    "akagari",
    "umurenge",
    "akarere",
    "isoko",
    "umuhinzi",
]
FOREIGN_ENTITIES = [
    "dollar",
    "dollars",
    "pound",
    "pounds",
    "euro",
    "euros",
    "cents",
    "pizza",
    "hamburger",
    "burger",
    "apple",
    "apples",
    "strawberry",
    "bacon",
    "cookie",
    "cookies",
    "london",
    "new york",
    "paris",
    "california",
    "america",
    "europe",
    "texas",
    "john",
    "mary",
    "mike",
    "sarah",
    "tom",
    "james",
    "emily",
    "david",
    "alex",
    "chris",
    "snow",
    "subway",
]


def _count(text: str, terms: list[str]) -> int:
    t = text.lower()
    return sum(len(re.findall(r"(?<!\w)" + re.escape(x) + r"(?!\w)", t)) for x in terms)


def localization_score(text: str):
    rw, fo = _count(text, RWANDAN_ENTITIES), _count(text, FOREIGN_ENTITIES)
    total = rw + fo
    return (rw / total if total else None), rw, fo


def corpus_localization(texts: list[str]):
    xs = [s for s, _, _ in map(localization_score, texts) if s is not None]
    return (sum(xs) / len(xs)) if xs else None


if __name__ == "__main__":
    for d in [
        "Ugabanyije ibirayi mu dupande tune, ufata kamwe: 1/4. Bigura 200 RWF.",
        "Cut a pizza into 4, take 1: 1/4. It costs 2 dollars.",
    ]:
        print(localization_score(d), "::", d)
