#!/usr/bin/env python3
"""v2: more sources, short-text and no-tone-mark augmentation, bigger char features.

Sources (train splits only; eval/ test sets are never touched):
  NaijaSenti tweets (yo/ig/ha/pcm), MasakhaNEWS train (all five),
  English tweets (tweet_eval train), Gutenberg (English).
Needs data/external/ from eval/README.md. Usage: python train_v2.py [--output model_v2.pkl]
"""
import argparse
import pickle
import random
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from classifier.collector import load_local_txt, load_naijasenti
from classifier.pipeline import LANG_NAMES, clean_text
from eval.testsets import build, english_tweets, news_sentences, strip_marks

CAP = 25_000  # sentences per language before augmentation


def collect() -> list[tuple[str, str]]:
    rows = []
    for code, name in LANG_NAMES.items():
        sents = news_sentences(code, "train")
        if code == "en":
            sents += english_tweets("train") + load_local_txt("en", 10**6)
        else:
            sents += load_naijasenti(code, 10**6)
        rows += [(s, name) for s in random.Random(0).sample(sorted(set(sents)), min(CAP, len(set(sents))))]
    return rows


def augment(rows, seed=0):
    rng, out = random.Random(seed), []
    for t, y in rows:
        out.append((t, y))
        words = t.split()
        if len(words) > 4 and rng.random() < 0.5:  # short snippets: people type 1-4 words
            k = rng.randint(1, 4)
            i = rng.randint(0, len(words) - k)
            out.append((" ".join(words[i:i + k]), y))
        if y in ("Yoruba", "Igbo") and rng.random() < 0.3:  # typed without tone marks
            out.append((strip_marks(t), y))
    return out


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), max_features=300_000,
                                  sublinear_tf=True, min_df=2)),
        ("clf", LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")),
    ])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="model_v2.pkl")
    args = ap.parse_args()

    rows = collect()
    test_texts = {clean_text(t) for rows_ in build().values() for t, _ in rows_}
    rows = [(clean_text(t), y) for t, y in rows]
    rows = [(t, y) for t, y in dict.fromkeys(rows) if t and t not in test_texts]
    print("sentences:", Counter(y for _, y in rows))

    train, dev = train_test_split(rows, test_size=0.05, random_state=42, stratify=[y for _, y in rows])
    dev_texts = {t for t, _ in dev}
    train = [(t, y) for t, y in augment(train) if t not in dev_texts]  # no dev leakage via snippets
    pipe = build_pipeline().fit(*zip(*train))
    print(classification_report([y for _, y in dev], pipe.predict([t for t, _ in dev]), digits=3))
    with open(args.output, "wb") as f:
        pickle.dump(pipe, f)
    print("saved", args.output)
