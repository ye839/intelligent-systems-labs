# -*- coding: utf-8 -*-
"""LR3: BM25 (своя реализация, параметры Lucene: k1=1.2, b=0.75).

Токенизация: нижний регистр, латиница и цифры, без стемминга,
со стоп-словами. Документ — заголовок + аннотация.
"""
import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP = set("""a an the of and or in on for to with by is are was were be been being this that
these those as at from into than then so such not no nor but if while during after before
between among within without under over we our it its their they them there here which who whom
can could may might must should would will shall do does did done have has had also more most
less least very much many any all both each other same own only just about above after again""".split())


def tokenize(text):
    return [t for t in TOKEN_RE.findall((text or "").lower()) if t not in STOP]


class BM25:
    """Оценка: sum IDF(t) * f(t,d)(k1+1) / (f(t,d) + k1(1 - b + b*|d|/avgdl))."""

    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.ids, self.doc_len, self.avgdl = [], [], 0.0
        self.postings = {}          # term -> {doc_idx: tf}
        self.n = 0

    def fit(self, documents):
        """documents: список (doc_id, text)."""
        self.ids = [d for d, _ in documents]
        self.postings, self.doc_len = {}, []
        for i, (_, text) in enumerate(documents):
            toks = tokenize(text)
            self.doc_len.append(len(toks))
            for term, tf in Counter(toks).items():
                self.postings.setdefault(term, {})[i] = tf
        self.n = len(self.ids)
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0
        return self

    def idf(self, term):
        df = len(self.postings.get(term, {}))
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def scores(self, query):
        """Разреженный результат: список (doc_idx, score) с положительной оценкой."""
        acc = {}
        for term in tokenize(query):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for i, tf in postings.items():
                dl = self.doc_len[i] or 1
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                acc[i] = acc.get(i, 0.0) + idf * tf * (self.k1 + 1) / denom
        return sorted(acc.items(), key=lambda x: (-x[1], x[0]))

    def search(self, query, k=20):
        """Top-k документов; при равенстве оценки выигрывает меньший doc_id."""
        out = []
        for i, s in self.scores(query):
            if s <= 0:
                continue
            out.append((self.ids[i], s))
            if len(out) >= k:
                break
        return out
