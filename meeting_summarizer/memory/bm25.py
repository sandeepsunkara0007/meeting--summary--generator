"""BM25 (Okapi) keyword retrieval.

A small, dependency-free implementation used as the keyword leg of hybrid
retrieval. Tokenization mirrors ``grounding.normalize`` so BM25 and the
grounding verifier share the same notion of a word.
"""
from __future__ import annotations

import math
import re
from typing import List, Sequence, Tuple

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return [w for w in _TOKEN.findall(text.lower()) if len(w) > 2]


class BM25:
    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.corpus = [tokenize(d) for d in documents]
        self.n = len(self.corpus)
        self.avgdl = (sum(len(d) for d in self.corpus) / self.n) if self.n else 0.0
        # document frequency per term
        df: dict[str, int] = {}
        for doc in self.corpus:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        self.idf = {t: math.log((self.n - c + 0.5) / (c + 0.5) + 1.0) for t, c in df.items()}
        self.doc_len = [len(d) for d in self.corpus]

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        qterms = tokenize(query)
        scores: List[float] = [0.0] * self.n
        for term in set(qterms):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, doc in enumerate(self.corpus):
                tf = doc.count(term)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * (self.doc_len[i] / self.avgdl))
                scores[i] += idf * (tf * (self.k1 + 1)) / denom
        ranked = sorted(((i, s) for i, s in enumerate(scores) if s > 0),
                        key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
