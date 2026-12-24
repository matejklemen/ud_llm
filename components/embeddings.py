"""Text embeddings, shared by further_reading (reference retrieval) and icl.py
(dense in-context example retrieval).

An embedder is any object with ``.embed(texts) -> vectors`` (e.g.
:class:`OpenAIEmbedder`), or a plain callable ``texts -> vectors`` (e.g. the
planner's ``openai_embedder()`` or ``SentenceTransformer(...).encode``).
"""
from __future__ import annotations

import os
from typing import Any, Callable, List, Optional, Protocol, Sequence

from openai import OpenAI

EmbedFn = Callable[[List[str]], Sequence[Sequence[float]]]


class Embedder(Protocol):
    """Minimal text -> vector interface."""

    def embed(self, texts: List[str]) -> List[List[float]]: ...


class OpenAIEmbedder:
    """Embedder for any OpenAI-compatible embeddings endpoint.

    By default the OpenAI API (needs OPENAI_API_KEY when used). For open models,
    point ``base_url`` at a local server, e.g.
    ``OpenAIEmbedder("nomic-embed-text", base_url="http://localhost:11434/v1")``
    for Ollama, or a vLLM server running an embedding model. The client is
    created on first use, so constructing this needs no key.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        batch_size: int = 256,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.base_url = base_url
        self.timeout = timeout  # seconds per attempt; the client's default is 10 minutes
        # Local servers usually ignore the key, but the OpenAI client requires one.
        self.api_key = api_key or (None if base_url is None else os.environ.get("OPENAI_API_KEY", "not-needed"))
        self._client: Optional[OpenAI] = None

    def embed(self, texts: List[str]) -> List[List[float]]:
        if self._client is None:
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout)
        vectors: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            # "float": plain numbers. The client's own default (base64) loads numpy just to decode them.
            resp = self._client.embeddings.create(
                model=self.model, input=texts[i : i + self.batch_size], encoding_format="float"
            )
            vectors.extend(d.embedding for d in resp.data)
        return vectors


def embedder_id(embedder: Any) -> Optional[str]:
    """A stable name for an embedder's model, used to keep cached vectors of
    different models apart: its ``cache_id`` attribute if set, else
    "<class>:<base_url or default>:<model>" when it has a ``model`` attribute
    (e.g. OpenAIEmbedder), else None (unknown: vectors are not cached)."""
    explicit = getattr(embedder, "cache_id", None)
    if explicit:
        return str(explicit)
    model = getattr(embedder, "model", None)
    if isinstance(model, str) and model:
        return f"{type(embedder).__name__}:{getattr(embedder, 'base_url', None) or 'default'}:{model}"
    return None


def embed_fn(embedder: Any) -> EmbedFn:
    """The embedding function of an embedder object or callable."""
    if hasattr(embedder, "embed"):
        return embedder.embed
    if callable(embedder):
        return embedder
    raise TypeError("embedder must have an .embed(texts) method or be callable on a list of texts")


def unit(vec: Sequence[float]) -> List[float]:
    """``vec`` scaled to length 1 (dot products of unit vectors are cosines)."""
    norm = sum(x * x for x in vec) ** 0.5 or 1.0
    return [x / norm for x in vec]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
