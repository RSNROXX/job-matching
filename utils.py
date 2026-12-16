"""Small helper functions shared by several notebooks (ranking metrics)."""
import numpy as np


def precision_at_k(labels, k):
    """labels: 0/1 list in ranked order (best first)."""
    return np.sum(labels[:k]) / k


def recall_at_k(labels, k):
    total = np.sum(labels)
    return np.sum(labels[:k]) / total if total > 0 else 0.0


def average_precision(labels):
    """Mean of precision@i at every position i where a relevant CV appears."""
    labels = np.asarray(labels)
    hits = np.where(labels == 1)[0]
    if len(hits) == 0:
        return 0.0
    precisions = [(j + 1) / (pos + 1) for j, pos in enumerate(hits)]
    return float(np.mean(precisions))


def ndcg_at_k(labels, k):
    labels = np.asarray(labels)
    gains = labels[:k] / np.log2(np.arange(2, min(k, len(labels)) + 2))
    ideal = np.sort(labels)[::-1][:k] / np.log2(np.arange(2, min(k, len(labels)) + 2))
    return float(gains.sum() / ideal.sum()) if ideal.sum() > 0 else 0.0


def reciprocal_rank(labels):
    hits = np.where(np.asarray(labels) == 1)[0]
    return 1.0 / (hits[0] + 1) if len(hits) > 0 else 0.0


def ranking_metrics(labels, k=10):
    """All metrics required by the assessment for ONE ranked list."""
    return {f'P@{k}': precision_at_k(labels, k),
            f'R@{k}': recall_at_k(labels, k),
            'AP': average_precision(labels),
            f'NDCG@{k}': ndcg_at_k(labels, k),
            'RR': reciprocal_rank(labels)}


def identity(tokens):
    """Used by TfidfVectorizer: our text is already a list of clean tokens, so do nothing."""
    return tokens


def doc_vector(tokens, model, idf=None):
    """Average the word2vec vectors of all tokens in one document.

    idf=None      -> plain mean pooling (every word counts the same)
    idf=dict      -> TF-IDF-weighted mean pooling (rare words count more)
    OOV handling  -> words the model has never seen are skipped.
                     If ALL words are unknown, return a zero vector.
    Returns (vector, oov_rate).
    """
    vectors, weights = [], []
    for t in tokens:
        if t in model.wv.key_to_index:
            vectors.append(model.wv[t])
            weights.append(idf.get(t, 1.0) if idf is not None else 1.0)
    if len(vectors) == 0:
        return np.zeros(model.vector_size), 1.0
    oov_rate = 1 - len(vectors) / len(tokens)
    return np.average(vectors, axis=0, weights=weights), oov_rate


# ---------------- text cleaning (same as 01_data_prep, reused by C3 and rank.py) ----------------
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_STOP = None
_LEMMATIZER = WordNetLemmatizer()
_LEMMA_CACHE = {}


def clean_tokens(text):
    global _STOP
    if _STOP is None:
        _STOP = set(stopwords.words('english'))
    text = text.lower()
    text = re.sub(r'[^a-z0-9+#.]', ' ', text)
    tokens = [t.rstrip('.') for t in text.split()]
    tokens = [t for t in tokens
              if t and t not in _STOP and not t.isdigit()
              and (len(t) > 1 or t in {'c', 'r'})]
    out = []
    for t in tokens:
        if t not in _LEMMA_CACHE:
            _LEMMA_CACHE[t] = _LEMMATIZER.lemmatize(t)
        out.append(_LEMMA_CACHE[t])
    return out


import hashlib


def stable_hash(word):
    """Same seed-hash as in 02_representation (needed again when loading the saved word2vec models)."""
    return int(hashlib.md5(word.encode('utf-8')).hexdigest()[:8], 16)
