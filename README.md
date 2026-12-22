# Nigerian Language Classifier

Detects **English**, **Yoruba**, **Igbo**, **Hausa**, and **Pidgin** from text.

**97.1% accuracy on Wikipedia text it never trained on**, against 95.2% for GlotLID, and **92.6% on Pidgin** where GlotLID gets 79.6%. Full comparison below.

## Why it exists

Most NLP tools ignore Nigerian languages. This is a small fix.

## Quick start

```bash
pip install scikit-learn
python train.py        # v1, from data/raw only
python train_v2.py     # v2, also needs data/external (see eval/README.md)
python demo.py         # uses model_v2.pkl if present
```

```python
from classifier import NigerianLangClassifier

clf = NigerianLangClassifier()
clf.predict("Bawo ni o se wa?")       # "Yoruba"
clf.predict("Kedu ka ị mere?")        # "Igbo"
clf.predict("Yaya dai?")              # "Hausa"
clf.predict("How you dey?")           # "Pidgin"
clf.predict("How is the weather?")    # "English"
```

## Datasets

The collector auto-loads whatever it can find, in priority order:

| Dataset | Languages | Type | Source |
|---------|-----------|------|--------|
| NaijaSenti | yo, ig, ha, pcm | Real tweets | [github.com/hausanlp/NaijaSenti](https://github.com/hausanlp/NaijaSenti) |
| JW300 | yo, ig, ha | Clean parallel text | [opus.nlpl.eu/JW300.php](https://opus.nlpl.eu/JW300.php) |
| Wikipedia API | en, yo, ig, ha | Random articles | live API |
| Gutenberg corpus | en | Books | NLTK |
| Embedded samples | en, yo, ig, ha | Hand-curated | ships with repo |

Place downloaded files in `data/raw/` — the collector picks them up automatically:

```
data/raw/
├── naijasenti/{yor,ibo,hau,pcm}/{train,dev,test}.tsv
├── jw300/               # TXT files: en-yo.txt, en-ig.txt, en-ha.txt
├── en/                  # Any .txt files, one sentence per line
├── yo/
├── ig/
└── ha/
```

Run `python download_datasets.py` for download URLs and instructions.

## Accuracy

Tested on sources outside the training data and compared with [GlotLID](https://huggingface.co/cis-lmu/glotlid) (restricted to these five languages). Method and data: [`eval/README.md`](eval/README.md). Raw numbers: [`eval/results.json`](eval/results.json).

| Test set (accuracy) | v1 (original) | **v2** | GlotLID |
|---|---|---|---|
| Wikipedia, never seen by any model | 94.8% | **97.1%** | 95.2% |
| News (MasakhaNEWS test) | 96.0% | **99.1%** | 88.4% |
| English tweets | 76.8% | 93.4% | **100%** |
| First 3 words only (Wikipedia) | 71.1% | **82.8%** | 82.2% |
| First word only (Wikipedia) | 42.9% | 60.4% | **60.8%** |
| Yoruba/Igbo with tone marks stripped | 98.8% | **99.0%** | 98.7% |

Pidgin recall on Wikipedia: v1 80.4%, **v2 92.6%**, GlotLID 79.6%.

The old headline, 99.4%, was a random split of the training pool: 5.4% of its test sentences also appeared in training, and its English was all from books. On ordinary English tweets that model scored 76.8%.

v2 adds MasakhaNEWS train articles for all five languages and English tweets, trains on 1–4 word snippets and on Yoruba/Igbo typed without tone marks, and uses more character features (`train_v2.py`).

### Where it still fails

- **English tweets full of names and hashtags** get called Pidgin ("Melania Trump writing her inauguration speech"). Pidgin is English-based, so this is the hardest pair. GlotLID gets every English tweet right.
- **One or two words** are close to a coin toss between related languages. On short text from a new source, v2 only ties GlotLID.
- **Code-switching** (a sentence that mixes languages) is not handled: the model gives one label.
- **Only five languages.** Text in any other language still gets one of the five labels.

## How it works

**Character n-grams (2–5) + TF-IDF + Logistic Regression.**

Char n-grams outperform word-level on morphologically rich languages like Yoruba and Igbo, where word boundaries don't carry as much signal.

```
text → char n-grams → TF-IDF vectorize → Logistic Regression → prediction
```

## What's next

- [x] Expand Pidgin training data (MasakhaNEWS, v2)
- [x] Test on text without tone marks (v2 trains on it)
- [x] Test outside the training sources, against GlotLID (`eval/`)
- [ ] English vs Pidgin on social media: hard negatives (English tweets with Nigerian names)
- [ ] Label code-switched sentences instead of forcing one language
- [ ] Wrap in FastAPI endpoint
- [ ] Deploy interactive demo to Hugging Face Spaces
