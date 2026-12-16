# -*- coding: utf-8 -*-
"""LR3: объединение выдач (RRF) и переранжирование cross-encoder.

RRF: score(d) = Σ_m 1 / (60 + rank_m(d)), учитываются только первые 20
результатов каждого метода. Документ с рангами 1 и 4 обходит документ,
который был первым только у одного метода.

Cross-encoder: модель читает пару «утверждение — документ» вместе.
Основной путь — sentence-transformers/ms-marco-MiniLM-L6-v2; если модели нет,
используется лексический переранжировщик (пересечение слов) — тот же
интерфейс, но качество другое, это указывается в отчёте.
"""
K_RRF = 60
DEPTH = 20


def rrf_fuse(rankings, depth=DEPTH, k=K_RRF):
    """rankings: список списков doc_id (по убыванию релевантности)."""
    acc = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking[:depth], 1):
            acc[doc_id] = acc.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(acc.items(), key=lambda x: (-x[1], x[0]))


class CrossEncoderReranker:
    kind = "cross-encoder"

    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L6-v2"):
        from sentence_transformers import CrossEncoder
        self.model_name = model_name
        self.model = CrossEncoder(model_name, max_length=512)

    def describe(self):
        return {"kind": self.kind, "model": self.model_name, "max_length": 512}

    def score(self, query, docs):
        """docs: список (doc_id, text). Возвращает [(doc_id, score)]."""
        if not docs:
            return []
        pairs = [[query, text] for _, text in docs]
        scores = self.model.predict(pairs, show_progress_bar=False)
        return sorted(((d, float(s)) for (d, _), s in zip(docs, scores)),
                      key=lambda x: (-x[1], x[0]))


class LexicalReranker:
    """Запасной вариант без модели: доля слов запроса, покрытых документом."""
    kind = "lexical-fallback"

    def __init__(self):
        from lr3.bm25 import tokenize
        self.tokenize = tokenize

    def describe(self):
        return {"kind": self.kind, "model": "coverage-of-query-terms"}

    def score(self, query, docs):
        q = set(self.tokenize(query))
        out = []
        for doc_id, text in docs:
            d = set(self.tokenize(text))
            cov = len(q & d) / len(q) if q else 0.0
            out.append((doc_id, cov))
        return sorted(out, key=lambda x: (-x[1], x[0]))


def make_reranker(kind="auto", model_name="cross-encoder/ms-marco-MiniLM-L6-v2"):
    if kind in ("auto", "ce"):
        try:
            return CrossEncoderReranker(model_name)
        except Exception:
            if kind == "ce":
                raise
    return LexicalReranker()
