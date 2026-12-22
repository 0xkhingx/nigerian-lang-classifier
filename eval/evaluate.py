"""Score language-ID models on the out-of-domain sets. Usage: python eval/evaluate.py [model.pkl ...]

GlotLID (cis-lmu/glotlid, 2,000+ languages) is restricted to our five labels: the
highest-scoring of eng/yor/ibo/hau/pcm wins, so it is not penalised for answering 'other'.
"""
import json
import pickle
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from classifier.pipeline import clean_text  # noqa: E402
from eval.testsets import NAMES, ROOT, build, stress  # noqa: E402

LABELS = list(NAMES.values())
GLOT = {"__label__eng_Latn": "English", "__label__yor_Latn": "Yoruba", "__label__ibo_Latn": "Igbo",
        "__label__hau_Latn": "Hausa", "__label__pcm_Latn": "Pidgin"}


def sklearn_model(path):
    with open(path, "rb") as f:
        pipe = pickle.load(f)
    return lambda texts: list(pipe.predict([clean_text(t) for t in texts]))


def glotlid():
    import fasttext
    m = fasttext.load_model(str(ROOT / "data" / "external" / "glotlid" / "model.bin"))

    def predict(texts):
        out = []
        for t in texts:
            # m.f.predict: fasttext's own predict() breaks on numpy 2; returns (prob, label), best first
            ranked = m.f.predict(t.replace("\n", " ") + "\n", -1, 0.0, "strict")
            out.append(next((GLOT[l] for _, l in ranked if l in GLOT), "English"))
        return out
    return predict


def score(predict, rows):
    texts, gold = zip(*rows)
    pred = predict(list(texts))
    present = sorted(set(gold))
    return {"n": len(rows), "acc": accuracy_score(gold, pred),
            "macro_f1": f1_score(gold, pred, labels=present, average="macro", zero_division=0),
            "recall": dict(zip(present, recall_score(gold, pred, labels=present, average=None, zero_division=0).round(3).tolist()))}


if __name__ == "__main__":
    paths = sys.argv[1:] or ["model.pkl"]
    models = {Path(p).stem: sklearn_model(p) for p in paths}
    models["glotlid"] = glotlid()
    sets = build()
    sets.update(stress(sets))
    results = {name: {s: score(fn, rows) for s, rows in sets.items()} for name, fn in models.items()}
    out = ROOT / "eval" / "results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    width = max(map(len, sets)) + 2
    print("accuracy".ljust(width) + "".join(m[:14].rjust(16) for m in models))
    for s in sets:
        print(s.ljust(width) + "".join(f"{results[m][s]['acc']:16.3f}" for m in models))
    print("\nper-language recall (news + wiki):")
    for m in models:
        print(" ", m, {k: round((results[m]['news']['recall'][k] + results[m]['wiki']['recall'][k]) / 2, 3) for k in LABELS})
    print(f"\nfull results: {out}")
