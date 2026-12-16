import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# -*- coding: utf-8 -*-
"""LR2: кодировщик текста.

Основной путь — sentence-transformers (bge-small-en-v1.5 / all-MiniLM-L6-v2).
Если библиотеки или модели нет, используется хешированный TF-IDF на 384
измерения: тот же интерфейс, та же нормализация, но близость словесная,
а не семантическая. В отчёте указывается, какой кодировщик использован.
"""
import numpy as np



class SentenceTransformerEncoder:
    kind = "sentence-transformers"

    def __init__(self, model_name="BAAI/bge-small-en-v1.5", device="cpu"):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.query_prefix = "query: " if "bge" in model_name.lower() else ""
        self.passage_prefix = "passage: " if "bge" in model_name.lower() else ""

    def describe(self):
        return {"kind": self.kind, "model": self.model_name, "dim": int(self.dim),
                "query_prefix": self.query_prefix, "passage_prefix": self.passage_prefix}

    def encode(self, texts, is_query=False):
        prefix = self.query_prefix if is_query else self.passage_prefix
        vecs = self.model.encode([prefix + t for t in texts], batch_size=64,
                                 convert_to_numpy=True, normalize_embeddings=True,
                                 show_progress_bar=False)
        return vecs.astype(np.float32)


class HashingTfidfEncoder:
    """Запасной путь без внешних моделей: хешированный TF-IDF, 384 измерения."""
    kind = "hashing-tfidf"

    def __init__(self, n_features=384):
        from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
        self.n_features = n_features
        self.vec = HashingVectorizer(n_features=n_features, alternate_sign=False,
                                     norm=None, lowercase=True, stop_words="english",
                                     ngram_range=(1, 2))
        self.tfidf = TfidfTransformer(sublinear_tf=True)
        self.dim = n_features
        self.fitted = False

    def describe(self):
        return {"kind": self.kind, "model": f"hashing-tfidf-{self.n_features}",
                "dim": int(self.dim), "ngram": "1-2", "stop_words": "english"}

    def fit(self, texts):
        counts = self.vec.transform(texts)
        self.tfidf.fit(counts)
        self.fitted = True
        return self

    def encode(self, texts, is_query=False):
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        if not self.fitted:
            raise RuntimeError("HashingTfidfEncoder: сначала fit на корпусе")
        from sklearn.preprocessing import normalize
        m = self.tfidf.transform(self.vec.transform(texts))
        return normalize(m).toarray().astype(np.float32)


def make_encoder(prefer="auto", model_name="BAAI/bge-small-en-v1.5"):
    if prefer in ("auto", "st"):
        try:
            return SentenceTransformerEncoder(model_name)
        except Exception:
            if prefer == "st":
                raise
    return HashingTfidfEncoder()
