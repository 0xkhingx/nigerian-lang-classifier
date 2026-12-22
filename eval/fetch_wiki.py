"""Fetch held-out Wikipedia sentences (never used for training) into data/external/wiki/{code}.txt."""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from classifier.collector import extract_sentences

OUT = Path(__file__).resolve().parent.parent / "data" / "external" / "wiki"
N = 600
UA = {"User-Agent": "nigerian-lang-classifier-eval/0.1 (research script)"}


def fetch(code: str, n: int) -> list[str]:
    seen: dict[str, None] = {}
    for _ in range(60):  # up to 60 batches of 20 random articles
        q = urllib.parse.urlencode({"action": "query", "format": "json", "generator": "random",
                                    "grnnamespace": 0, "grnlimit": 20, "prop": "extracts",
                                    "explaintext": 1, "exintro": 1, "exlimit": 20})  # full extracts are capped at 1 page/request
        req = urllib.request.Request(f"https://{code}.wikipedia.org/w/api.php?{q}", headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                pages = json.loads(r.read().decode()).get("query", {}).get("pages", {})
        except OSError:
            time.sleep(3)
            continue
        for p in pages.values():
            for s in extract_sentences(p.get("extract", "")):
                if len(s.split()) >= 5:
                    seen[s] = None
        if len(seen) >= n:
            break
        time.sleep(0.5)
    return list(seen)[:n]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for code in ["en", "yo", "ig", "ha", "pcm"]:
        sents = fetch(code, N)
        (OUT / f"{code}.txt").write_text("\n".join(sents), encoding="utf-8")
        print(code, len(sents))
