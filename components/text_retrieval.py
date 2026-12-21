"""Similarity search over short texts, shared by the in-context example
retrieval of the planner (planning/examples.py) and of the components (icl.py).

    TfidfIndex(texts).scores(query)               dependency-free (unigrams + bigrams)
    DenseIndex(texts, embedder).scores(query)     cosine similarity of embeddings

Both return one score per indexed text, in index order. A TF-IDF index is good
enough for small, hand-reviewed example pools; use a dense index (any embedder,
see components/embeddings.py) for larger or more varied ones.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List

from .embeddings import dot, embed_fn, unit

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
STOPWORDS = frozenset(
    "a an the of in on at to for and or is are be been what which how does do did "
    "with by from as that this it its than vs versus there their language languages".split()
)


def tokens(text: str) -> List[str]:
    toks = [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]  # unigrams + bigrams


class TfidfIndex:
    def __init__(self, texts: List[str]) -> None:
        docs = [Counter(tokens(t)) for t in texts]
        n = len(docs)
        df = Counter(tok for d in docs for tok in d)
        self.idf = {tok: math.log((1 + n) / (1 + c)) + 1.0 for tok, c in df.items()}
        self.vecs = [self._weigh(d) for d in docs]

    def _weigh(self, counts: Counter) -> Dict[str, float]:
        vec = {t: (1 + math.log(c)) * self.idf[t] for t, c in counts.items() if t in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def scores(self, text: str) -> List[float]:
        q = self._weigh(Counter(tokens(text)))
        return [sum(w * d.get(t, 0.0) for t, w in q.items()) for d in self.vecs]


class DenseIndex:
    def __init__(self, texts: List[str], embedder: Any) -> None:
        self.embed = embed_fn(embedder)
        self.vecs = [unit([float(x) for x in v]) for v in self.embed(texts)]

    def scores(self, text: str) -> List[float]:
        q = unit([float(x) for x in self.embed([text])[0]])
        return [dot(q, v) for v in self.vecs]
