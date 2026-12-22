# Out-of-domain evaluation

The original 99.4% came from a random split of one pool (NaijaSenti tweets + Gutenberg English). This folder tests on sources the original model never saw, and compares with [GlotLID](https://huggingface.co/cis-lmu/glotlid), an open language-ID model for 2,000+ languages.

## Get the data (not in git)

```bash
mkdir -p data/external/{masakhanews,tweet_eval,glotlid}
for l in eng hau ibo pcm yor; do for s in train test; do
  curl -L -o data/external/masakhanews/$l-$s.parquet https://huggingface.co/api/datasets/masakhane/masakhanews/parquet/$l/$s/0.parquet
done; done
for s in train test; do
  curl -L -o data/external/tweet_eval/sentiment-$s.parquet https://huggingface.co/api/datasets/cardiffnlp/tweet_eval/parquet/sentiment/$s/0.parquet
done
curl -L -o data/external/glotlid/model.bin https://huggingface.co/cis-lmu/glotlid/resolve/main/model.bin   # 781 MB
python eval/fetch_wiki.py   # 600 random Wikipedia sentences per language
```

## Run

```bash
pip install scikit-learn pandas pyarrow fasttext-wheel   # fasttext-wheel needs Python <= 3.12
python train_v2.py                                       # -> model_v2.pkl
python eval/evaluate.py model.pkl model_v2.pkl           # -> eval/results.json
```

## Test sets (500 sentences per language each)

| Set | Source | Seen in training? |
|---|---|---|
| news | MasakhaNEWS **test** split | v1: no. v2: same outlets, different articles (train split) |
| wiki | Random Wikipedia intros (en, yo, ig, ha, pcm) | Never |
| tweets | English tweets, tweet_eval **test** split | v1: no. v2: different tweets (train split) |
| short / marks stripped | First 1–5 words, or Yoruba/Igbo with tone marks and under-dots removed | Derived from news + wiki |

GlotLID is restricted to our five labels (the best-scoring of the five wins), so it is never penalised for answering a sixth language. Nothing was tuned on these sets: v2 has one configuration, chosen before scoring.
