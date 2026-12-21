"""Core logic of further_reading: rank verified references by similarity.

    ReferenceIndex(references, embedder).search(text, top_k)   the ranking
    query_text(inputs)                                       what a step searches for
    find_references(text, references_path=...)              one call (scripts, an API)

Every reference is embedded once (title + author + summary, see references.py),
and ranked by cosine similarity to the search text. Reference vectors are cached
on disk (vector_cache.py), so a reference is embedded only when it is new or
changed, not every time the agent starts. Only
database entries are returned, each with its ``score``: nothing is generated or
edited. No language model is involved, only an embedding model.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from ..common import as_text
from ..embeddings import Embedder, OpenAIEmbedder, dot, embed_fn, embedder_id, unit
from .references import DEFAULT_REFERENCES_PATH, load_references, reference_text
from .schemas import ReadingReport, ReadingResult
from .vector_cache import VectorCache, default_cache_path, text_key

# Where the vectors are cached: "auto" = next to the database; None = no cache; or a path.
CacheSetting = Optional[str]
AUTO = "auto"


class ReferenceIndex:
    """References and their (lazily computed) unit embedding vectors."""

    def __init__(self, references: List[Dict[str, Any]], embedder: Any, *, cache: Optional[VectorCache] = None) -> None:
        self.references = references
        self.embed = embed_fn(embedder)
        self.cache = cache
        self._vectors: Optional[List[List[float]]] = None
        self.embedded = self.from_cache = 0  # counts, after the vectors were computed

    @classmethod
    def from_file(
        cls,
        path: Optional[str],
        embedder: Any,
        *,
        cache_path: CacheSetting = AUTO,
        model_id: Optional[str] = None,
    ) -> "ReferenceIndex":
        """The index of the database at ``path`` (empty, with a message, if it is missing).

        ``cache_path``: "auto" (a directory next to the database), a directory
        path, or None (no cache). ``model_id`` names the embedding model in the cache (default:
        embeddings.embedder_id); without one the vectors are not cached.
        """
        if not (path and os.path.exists(path)):
            print(f"\tfurther_reading: no reference DB at '{path}'; returning no references.")
            return cls([], embedder)
        cache = None
        if cache_path:
            model_id = model_id or embedder_id(embedder)
            if model_id:
                cache = VectorCache(default_cache_path(path) if cache_path == AUTO else cache_path, model_id)
            else:
                print("\tfurther_reading: the embedder has no model name (set its `cache_id`), so its "
                      "vectors are not cached on disk.")
        return cls(load_references(path), embedder, cache=cache)

    @property
    def vectors(self) -> List[List[float]]:
        """Unit vectors of the references: cached ones are read, the rest embedded
        (in one call) and added to the cache."""
        if self._vectors is None:
            texts = [reference_text(r) for r in self.references]
            keys = [text_key(t) for t in texts]
            raw: List[Optional[List[float]]] = [self.cache.get(k) if self.cache else None for k in keys]
            missing = [i for i, v in enumerate(raw) if v is None]
            if missing:
                for i, v in zip(missing, self.embed([texts[i] for i in missing])):
                    raw[i] = [float(x) for x in v]
            self.embedded, self.from_cache = len(missing), len(texts) - len(missing)
            if self.cache is not None:
                print(f"\tfurther_reading: {self.from_cache} reference vector(s) from the cache "
                      f"'{self.cache.path}', {self.embedded} embedded now.")
                if missing or set(self.cache.vectors) != set(keys):
                    for i in missing:
                        self.cache.put(keys[i], raw[i], label=self.references[i].get("title"))
                    self.cache.save(keep=keys)
            self._vectors = [unit(v) for v in raw]  # type: ignore[arg-type]
        return self._vectors

    def search(self, text: str, top_k: int = 5, min_score: Optional[float] = None) -> List[Dict[str, Any]]:
        """The ``top_k`` most similar references (copies, with ``score``), best first;
        those below ``min_score`` are dropped."""
        if not self.references or not text:
            return []
        vectors = self.vectors  # the database is embedded (once) before the query
        q = unit(self.embed([text])[0])
        scored = sorted(((dot(q, v), r) for r, v in zip(self.references, vectors)), key=lambda t: t[0], reverse=True)
        return [
            {**r, "score": round(score, 4)}
            for score, r in scored[:top_k]
            if min_score is None or score >= float(min_score)
        ]


def query_text(inputs: Dict[str, Any], max_chars: int = 8000) -> str:
    """The search text for a step: all its inputs, as text, joined and capped."""
    return "\n\n".join(as_text(v, 4000) for v in inputs.values()).strip()[:max_chars]


def search_references(
    index: ReferenceIndex, text: str, *, top_k: int = 5, min_score: Optional[float] = None
) -> ReadingResult:
    results = index.search(text, top_k, min_score)
    report = ReadingReport(references_in_db=len(index.references), returned=len(results), query_chars=len(text))
    return ReadingResult(references=results, report=report)


def find_references(
    text: str,
    *,
    references_path: Optional[str] = DEFAULT_REFERENCES_PATH,
    embedder: Optional[Embedder] = None,
    top_k: int = 5,
    min_score: Optional[float] = None,
    cache_path: CacheSetting = AUTO,
) -> ReadingResult:
    """Search the database at ``references_path`` for ``text`` (default embedder:
    :class:`OpenAIEmbedder`; vectors cached next to the database unless
    ``cache_path=None``). Reuse a ReferenceIndex for many searches."""
    index = ReferenceIndex.from_file(references_path, embedder or OpenAIEmbedder(), cache_path=cache_path)
    return search_references(index, text, top_k=top_k, min_score=min_score)
