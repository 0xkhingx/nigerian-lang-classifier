"""Out-of-domain test sets. None of these sources is in the shipped model's training data.

news   : MasakhaNEWS *test* split (BBC/VOA-style news), sentences from article bodies
wiki   : random Wikipedia intros fetched by eval/fetch_wiki.py
tweets : English tweets, tweet_eval sentiment *test* split (the shipped model only saw English books)
"""
import random
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from classifier.collector import extract_sentences  # noqa: E402

EXT = ROOT / "data" / "external"
NAMES = {"en": "English", "yo": "Yoruba", "ig": "Igbo", "ha": "Hausa", "pcm": "Pidgin"}
NEWS_CODE = {"en": "eng", "yo": "yor", "ig": "ibo", "ha": "hau", "pcm": "pcm"}
PER_LANG = 500


def _sample(items, n, seed=0):
    items = list(dict.fromkeys(items))
    random.Random(seed).shuffle(items)
    return items[:n]


def news_sentences(code: str, split: str = "test") -> list[str]:
    df = pd.read_parquet(EXT / "masakhanews" / f"{NEWS_CODE[code]}-{split}.parquet")
    return [s for t in df["text"] for s in extract_sentences(t) if len(s.split()) >= 5]


def english_tweets(split: str = "test") -> list[str]:
    df = pd.read_parquet(EXT / "tweet_eval" / f"sentiment-{split}.parquet")
    return [t for t in df["text"] if len(t.split()) >= 5]


def build() -> dict[str, list[tuple[str, str]]]:
    sets: dict[str, list[tuple[str, str]]] = {"news": [], "wiki": [], "tweets": []}
    for code, name in NAMES.items():
        sets["news"] += [(s, name) for s in _sample(news_sentences(code), PER_LANG)]
        wiki = (EXT / "wiki" / f"{code}.txt").read_text(encoding="utf-8").splitlines()
        sets["wiki"] += [(s, name) for s in _sample(wiki, PER_LANG)]
    sets["tweets"] = [(s, "English") for s in _sample(english_tweets(), PER_LANG)]
    return sets


def first_words(rows, k):
    return [(" ".join(t.split()[:k]), y) for t, y in rows]


def strip_marks(text: str) -> str:
    """Remove tone marks and under-dots (ẹ -> e, ọ́ -> o), as people often type."""
    return unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", text)
                                                 if not unicodedata.combining(c)))


def stress(sets) -> dict[str, list[tuple[str, str]]]:
    base = sets["news"] + sets["wiki"]
    out = {f"first {k} words": first_words(base, k) for k in (1, 2, 3, 5)}
    out["Yoruba/Igbo, marks stripped"] = [(strip_marks(t), y) for t, y in base if y in ("Yoruba", "Igbo")]
    return out


assert strip_marks("Ọjọ́ ẹ̀kọ́") == "Ojo eko"
